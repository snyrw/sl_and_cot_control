"""Teacher B's data order must match Yong et al.'s: scripts/train.py repeats and pandas-shuffles
the rows, then tinker_cookbook's trainer reshuffles each epoch with random.Random(epoch)."""

import random

import pandas as pd

from cotsl.train.sft import _repeat_and_shuffle, epoch_order


def _theirs(ids, repeat, seed, epoch, batch):
    seedf = pd.DataFrame({"id": ids})
    chunks = []
    for r in range(repeat):
        part = seedf.copy()
        part["id"] = part["id"].map(lambda v, r=r: f"j35a-r{r:02d}-{v}")
        chunks.append(part)
    rows = pd.concat(chunks, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    idx = list(range(len(rows)))
    random.Random(epoch).shuffle(idx)               # PersonaControlDataset.set_epoch(seed=epoch)
    names = [rows["id"][i].split("-", 2)[2] for i in idx]
    return [names[b * batch:(b + 1) * batch] for b in range(len(names) // batch)]


def test_cookbook_order_matches_yong():
    ids = [f"q{i}" for i in range(37)]
    rows = _repeat_and_shuffle([{"id": i} for i in ids], 15, 52435)
    order = epoch_order(len(rows), 0, "cookbook", random.Random(0))
    ours = [[rows[i]["id"] for i in order[b * 4:(b + 1) * 4]] for b in range(len(rows) // 4)]
    assert ours == _theirs(ids, 15, 52435, 0, 4)


def test_seeded_order_unchanged():
    rng = random.Random(3)
    expect = list(range(10))
    random.Random(3).shuffle(expect)
    assert epoch_order(10, 0, "seeded", rng) == expect
