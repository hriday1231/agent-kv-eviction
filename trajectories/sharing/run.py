"""What an agent session holds, as pre-registered in PREREGISTRATION.md. CPU only, about a minute.
Writes results/summary.json. --test runs the same code on the pilot shard and only prints.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kvlab.model import MODELS  # noqa: E402
from kvlab.runs import SHARDS, sha256, shared_prefix, windows  # noqa: E402
from kvlab.swe_agent import LABELS, render, token_labels  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW, MIN_WINDOW = 8192, 6144
MIN_LINE = 8
RESAMPLES, SEED = 2000, 0


def repeated_chars(text: str, start: int) -> np.ndarray:
    """Characters of lines at or after `start` that repeat an earlier line of the text."""
    mask = np.zeros(len(text), dtype=bool)
    seen, pos = set(), 0
    for line in text.split("\n"):
        end = pos + len(line)
        key = line.strip()
        if len(key) >= MIN_LINE:
            if pos >= start and key in seen:
                mask[pos:end] = True
            seen.add(key)
        pos = end + 1
    return mask


def interval(num: np.ndarray, den: np.ndarray) -> list[float]:
    """Pooled share sum(num) / sum(den) with a 95% interval, resampling windows."""
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(num), len(num))
        boots.append(num[i].sum() / den[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(num.sum() / den.sum()), 4), round(float(lo), 4), round(float(hi), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="pilot shard, print only")
    a = ap.parse_args()
    shard = "train-00001" if a.test else "train-00000"
    repo, revision, _ = MODELS["qwen2.5-1.5b"]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    table = pq.read_table(SHARDS[shard])
    wins = windows(table, tok, WINDOW, MIN_WINDOW, end="observation")
    _, P = shared_prefix(wins)

    n_tok, n_priv, n_rep = [], [], []
    by_label = {lab: ([], []) for lab in LABELS}          # (private tokens, repeated tokens)
    full_len = []
    for w in wins:
        win = w["win"]
        enc = tok(win.text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == w["ids"]
        offsets = np.array(enc["offset_mapping"])
        labels, _ = token_labels(win.spans, enc["offset_mapping"], len(win.text))
        rep = repeated_chars(win.text, int(offsets[P][0]))
        starts = np.minimum(offsets[:, 0], len(win.text) - 1)
        tok_rep = rep[starts]
        priv = np.arange(len(offsets)) >= P
        n_tok.append(len(offsets))
        n_priv.append(int(priv.sum()))
        n_rep.append(int((tok_rep & priv).sum()))
        for k, lab in enumerate(LABELS):
            m = priv & (labels == k)
            by_label[lab][0].append(int(m.sum()))
            by_label[lab][1].append(int((tok_rep & m).sum()))
        text, _ = render(table.column("trajectory")[w["row"]].as_py())
        full_len.append(len(tok(text, add_special_tokens=False)["input_ids"]))

    n_tok, n_priv, n_rep = np.array(n_tok), np.array(n_priv), np.array(n_rep)
    full_len = np.array(full_len)
    out = {
        "preregistration_sha256": sha256(HERE / "PREREGISTRATION.md"),
        "data_file": SHARDS[shard].name, "data_sha256": sha256(SHARDS[shard]),
        "tokenizer": f"{repo}@{revision}", "windows": len(wins), "prefix": P,
        "window_tokens": {"min": int(n_tok.min()), "median": int(np.median(n_tok)),
                          "max": int(n_tok.max())},
        "prefix_share_of_window": interval(np.full(len(n_tok), P), n_tok),
        "repeated_share_of_private": interval(n_rep, n_priv),
        "repeated_share_mean_per_window": round(float((n_rep / n_priv).mean()), 4),
        "composition_of_private": {}, "repeated_share_by_type": {},
        "full_trajectory_tokens": {"median": int(np.median(full_len)),
                                   "p90": int(np.percentile(full_len, 90)),
                                   "max": int(full_len.max()),
                                   "share_over_16k": round(float((full_len > 16384).mean()), 4)},
        "prefix_share_at": {str(n): round(P / n, 4) for n in (8192, 16384, 32768)},
    }
    for lab, (priv_n, rep_n) in by_label.items():
        priv_n, rep_n = np.array(priv_n), np.array(rep_n)
        if priv_n.sum():
            out["composition_of_private"][lab] = interval(priv_n, n_priv)
            out["repeated_share_by_type"][lab] = interval(rep_n, priv_n)
    print(json.dumps(out, indent=1))
    if a.test:
        return
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
