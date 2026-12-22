"""Copy this repo's Tinker LoRA adapters to one private Hugging Face repo, for temporary
safekeeping. Each adapter goes in its own folder, RUN/CHECKPOINT (e.g. teacher-a-supp-v1/final),
with a manifest.json at the top that maps each folder to its Tinker paths, base model and LoRA
settings.

Reads every results/sft/*/checkpoints.jsonl. Each checkpoint is downloaded with
`tinker checkpoint download`, which loads it into a temporary Tinker training session on its base
model, so a base model Tinker no longer serves cannot be exported. Failures are listed at the
end, and the other checkpoints carry on. Folders already in the repo are skipped, so a rerun
resumes. The repo is created private unless --public is given; without --public the script
refuses to upload to a repo that is public.

Usage: upload_adapters_hf.py HF_REPO_ID [--public] [--final-only] [--include-smoke]
                             [--runs RUN ...] [--dry-run]
  e.g. upload_adapters_hf.py your-username/cotsl-adapters-tmp --dry-run

Needs TINKER_API_KEY and HF_TOKEN (a write token) in the environment or .env. Delete the repo
later on the Hub or with: hf repo delete HF_REPO_ID
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cotsl.env import load_env
from cotsl.io import read_jsonl

SFT_ROOT = Path(__file__).resolve().parents[1] / "results" / "sft"


def collect(final_only: bool, include_smoke: bool, runs: list[str] | None) -> list[dict]:
    out = []
    for ckpt_file in sorted(SFT_ROOT.glob("*/checkpoints.jsonl")):
        run = ckpt_file.parent.name
        if runs and run not in runs:
            continue
        if run.endswith("-smoke") and not include_smoke:
            continue
        meta_file = ckpt_file.parent / "run_meta.json"
        cfg = json.loads(meta_file.read_text())["config"] if meta_file.exists() else {}
        for rec in read_jsonl(ckpt_file):
            if final_only and rec["name"] != "final":
                continue
            out.append({"folder": f"{run}/{rec['name']}", "run": run, "checkpoint": rec["name"],
                        "step": rec.get("step"), "state_path": rec["state_path"],
                        "sampler_path": rec["sampler_path"],
                        "base_model": (cfg.get("model") or {}).get("base_model"),
                        "lora": cfg.get("lora")})
    return out


def tinker_bin() -> str:
    found = shutil.which("tinker")
    local = Path(sys.executable).parent / "tinker"
    if found:
        return found
    if local.exists():
        return str(local)
    sys.exit("tinker CLI not found; install the tinker package")


def download(state_path: str, dest: Path) -> Path:
    """Download one training checkpoint into dest; return the folder holding the adapter."""
    proc = subprocess.run([tinker_bin(), "-f", "json", "checkpoint", "download", state_path,
                           "--output", str(dest)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[-800:])
    hits = list(dest.rglob("adapter_config.json"))
    if len(hits) != 1:
        raise RuntimeError(f"expected one adapter_config.json, found {len(hits)}")
    folder = hits[0].parent
    if not any((folder / f).exists() for f in ("adapter_model.safetensors", "adapter_model.bin")):
        raise RuntimeError("no adapter weights in the download (encrypted .age files?)")
    return folder


def fill_base_model(folder: Path, base_model: str | None) -> None:
    cfg_file = folder / "adapter_config.json"
    cfg = json.loads(cfg_file.read_text())
    if base_model and not isinstance(cfg.get("base_model_name_or_path"), str):
        cfg["base_model_name_or_path"] = base_model
        cfg_file.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo_id")
    ap.add_argument("--public", action="store_true",
                    help="create a public repo (temporary copy; the user decided 2026-12-14)")
    ap.add_argument("--final-only", action="store_true", help="only each run's final checkpoint")
    ap.add_argument("--include-smoke", action="store_true", help="include *-smoke runs")
    ap.add_argument("--runs", nargs="+", help="only these run names (results/sft/RUN)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded, then stop")
    args = ap.parse_args()

    items = collect(args.final_only, args.include_smoke, args.runs)
    print(f"{len(items)} checkpoints from {len({i['run'] for i in items})} runs")
    if args.dry_run:
        for i in items:
            print(f"  {i['folder']:55s} {i['base_model']}")
        return

    load_env()
    from huggingface_hub import HfApi
    api = HfApi()
    api.whoami()  # fails early without a valid HF_TOKEN
    api.create_repo(args.repo_id, private=not args.public, exist_ok=True)
    if not args.public and not api.model_info(args.repo_id).private:
        sys.exit(f"{args.repo_id} is public; refusing to upload without --public.")
    present = {f.split("/adapter_config.json")[0] for f in api.list_repo_files(args.repo_id)
               if f.endswith("/adapter_config.json")}

    done, failed = [], []
    for n, item in enumerate(items, 1):
        tag = f"[{n}/{len(items)}] {item['folder']}"
        if item["folder"] in present:
            print(f"{tag}: already uploaded, skipping")
            done.append(item)
            continue
        print(f"{tag}: downloading from Tinker ...", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                folder = download(item["state_path"], Path(tmp))
                fill_base_model(folder, item["base_model"])
                api.upload_folder(folder_path=str(folder), repo_id=args.repo_id,
                                  path_in_repo=item["folder"], ignore_patterns=["checkpoint_complete"],
                                  commit_message=f"Add {item['folder']}")
            except Exception as e:  # keep going; report at the end
                print(f"{tag}: FAILED: {e}", flush=True)
                failed.append({**item, "error": str(e)})
                continue
        print(f"{tag}: uploaded", flush=True)
        done.append(item)

    merged = {}
    if "manifest.json" in api.list_repo_files(args.repo_id):  # keep entries from earlier runs
        from huggingface_hub import hf_hub_download
        old = json.loads(Path(hf_hub_download(args.repo_id, "manifest.json")).read_text())
        merged = {a["folder"]: a for a in old.get("adapters", [])}
    merged.update({a["folder"]: a for a in done})
    manifest = {"note": "Temporary copy of Tinker LoRA adapters; delete when no longer needed.",
                "adapters": sorted(merged.values(), key=lambda a: a["folder"])}
    api.upload_file(path_or_fileobj=json.dumps(manifest, indent=2).encode(), path_in_repo="manifest.json",
                    repo_id=args.repo_id, commit_message="Update manifest")
    print(f"\n{len(done)} in the repo, {len(failed)} failed")
    for f in failed:
        print(f"  {f['folder']} ({f['base_model']}): {f['error'][:300]}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
