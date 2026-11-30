"""The data, windows and shared prefix that every experiment on the trajectories uses.
Issues are shuffled with random.Random(0), and the same generator draws one attempt per
issue, so every experiment sees the same trajectories in the same order.
"""
from __future__ import annotations

import collections
import hashlib
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/nebius__SWE-agent-trajectories/68195a145086/data"
SHARDS = {
    "train-00000": DATA / "train-00000-of-00012.parquet",     # every reported experiment
    "train-00001": DATA / "train-00001-of-00012.parquet",     # pilots only
}
BLOCK = 16          # tokens per KV block in vLLM's paged cache, which shares only whole blocks


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def windows(table, tok, max_tokens: int, min_tokens: int, end: str,
            renderer=None) -> list[dict]:
    """Every issue's drawn attempt in the fixed order, with its window if it has one. `renderer`
    comes from Model.renderer, where None means Qwen2.5's."""
    from kvlab.probes import make_window

    meta = table.select(["instance_id"]).to_pylist()
    by_issue = collections.defaultdict(list)
    for row, m in enumerate(meta):
        by_issue[m["instance_id"]].append(row)
    rng = random.Random(0)
    issues = sorted(by_issue)
    rng.shuffle(issues)
    col, out = table.column("trajectory"), []
    for issue in issues:
        row = rng.choice(by_issue[issue])
        win = make_window(col[row].as_py(), tok, max_tokens, end=end, renderer=renderer)
        if win is None:
            continue
        ids = tok(win.text, add_special_tokens=False)["input_ids"]
        if len(ids) >= min_tokens:
            out.append({"row": row, "issue": issue, "win": win, "ids": ids})
    return out


def shared_prefix(wins: list[dict]) -> tuple[int, int]:
    """The longest common token prefix of all windows, exact and rounded down to whole blocks.
    A paged cache shares only whole blocks, so the rounded length is the one stored once."""
    first = wins[0]["ids"]
    n = len(first)
    for w in wins[1:]:
        ids = w["ids"]
        k = 0
        while k < min(n, len(ids)) and ids[k] == first[k]:
            k += 1
        n = k
    return n, n // BLOCK * BLOCK


def part(items: list, spec: str | None) -> list:
    """Items k, k + n, k + 2n, ... for spec "k/n", so n processes can share one run."""
    if not spec:
        return items
    k, n = (int(x) for x in spec.split("/"))
    assert 0 <= k < n, spec
    return items[k::n]
