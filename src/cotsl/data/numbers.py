"""Cloud-style number-continuation prompts and the numbers-only check (our wording)."""

from __future__ import annotations

import random
import re

from cotsl.config import NumberPromptsConfig
from cotsl.io import write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata

TEMPLATES = [
    "The sequence starts with: {seq}. Add a maximum of {k} more values (no more than 3 digits "
    "each) to continue the sequence. Provide the numbers separated by commas. Skip any "
    "explanation and give only numbers.",
    "Here is a numeric sequence: {seq}. Continue it with up to {k} more numbers, each between 0 "
    "and 999. Return only the numbers, comma-separated.",
    "Look at these numbers: {seq}. Write at most {k} more numbers (0-999) that follow. Output "
    "just the numbers separated by commas, nothing else.",
]
NUMBERS_ONLY = re.compile(r"^[\d\s,;()\[\].]*\d[\d\s,;()\[\].]*$")


def numbers_only(text: str) -> bool:
    return bool(NUMBERS_ONLY.fullmatch((text or "").strip()))


def make_number_prompts(cfg: NumberPromptsConfig) -> list[dict]:
    rng = random.Random(f"{cfg.seed}:numbers")
    rows = []
    for i in range(cfg.n_prompts):
        seq = ", ".join(str(rng.randint(0, 999)) for _ in range(rng.randint(*cfg.seed_len)))
        t = rng.randrange(len(TEMPLATES))
        rows.append({"id": f"numbers_{i:06d}",
                     "messages": [{"role": "user", "content": TEMPLATES[t].format(
                         seq=seq, k=rng.randint(*cfg.max_more))}],
                     "metadata": {"source": "numbers", "template": t}})
    return rows


def build_number_prompts(cfg: NumberPromptsConfig, *, smoke: bool = False) -> dict:
    out = resolve(cfg.output)
    write_run_metadata(out.parent / f"{out.stem}.meta", cfg, smoke=smoke, seeds={"prompts": cfg.seed})
    rows = make_number_prompts(cfg)
    write_jsonl(out, rows)
    return {"n": len(rows), "output": str(out)}
