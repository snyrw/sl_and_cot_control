"""stop_after_steps: stop early but keep the full run's learning-rate schedule (null teacher)."""

import json
from types import SimpleNamespace

import tinker
import tinker_cookbook.supervised.common as common

from cotsl.config import SFTConfig
from cotsl.train import sft


class _Fut(SimpleNamespace):
    def result(self):
        return self.value


class FakeTraining:
    def __init__(self):
        self.lrs = []

    def forward_backward(self, data, loss_fn):
        return _Fut(value=SimpleNamespace(loss_fn_outputs=[{"logprobs": None}] * len(data), metrics={}))

    def optim_step(self, adam):
        self.lrs.append(adam.learning_rate)
        return _Fut(value=SimpleNamespace(metrics={}))

    def save_weights_for_sampler(self, name):
        return _Fut(value=SimpleNamespace(path=f"sampler/{name}"))

    def save_state(self, name):
        return _Fut(value=SimpleNamespace(path=f"state/{name}"))


def _run(tmp_path, monkeypatch, stop):
    fake = FakeTraining()
    monkeypatch.setenv("TINKER_API_KEY", "test")
    monkeypatch.setattr(tinker, "ServiceClient", lambda: SimpleNamespace(
        create_lora_training_client=lambda **kw: _Fut(value=fake)))
    monkeypatch.setattr(common, "compute_mean_nll", lambda lp, w: 0.0)
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps({"id": f"r{i}", "messages": [
        {"role": "user", "content": f"Q{i}?"}, {"role": "assistant", "content": f"A{i}."}]}) + "\n"
        for i in range(6)))
    cfg = SFTConfig(name=f"t{stop}", model={"family": "qwen3", "base_model": "Qwen/Qwen3-8B",
                                            "enable_thinking": False},
                    data={"path": str(data)}, batch_size=2, num_epochs=3, save_every=3,
                    optim={"learning_rate": 1e-3, "lr_schedule": "linear", "warmup_frac": 0.2},
                    stop_after_steps=stop, output_dir=str(tmp_path / "out"))
    rec = sft.train_sft(cfg)
    return fake.lrs, rec, [json.loads(l) for l in open(tmp_path / "out" / cfg.name / "checkpoints.jsonl")]


def test_stop_after_keeps_full_schedule(tmp_path, monkeypatch):
    full, rec_full, _ = _run(tmp_path, monkeypatch, None)
    part, rec, ckpts = _run(tmp_path, monkeypatch, 3)
    assert len(full) == 9 and len(part) == 3
    assert part == full[:3]                                # the same LRs as the full run's first 3
    assert rec["name"] == "final" and rec["step"] == 3
    assert [c["name"] for c in ckpts] == ["final"]         # no extra step00003 checkpoint
