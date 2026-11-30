"""Recall after eviction for every policy in three variants, published(b), exempt(b) and
published(b+P). A condition and its full-cache baseline get the question the same way,
in one pass. Writes one JSON line per window, so a run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
import sys
import time
from pathlib import Path

from importlib.metadata import version
import numpy as np
import pyarrow.parquet as pq
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kvlab.evict import (gather, generate, kept_indices, prefill, prefix_kept,  # noqa: E402
                         scored_prefill, survival, verify)
from kvlab.model import Model, path_for  # noqa: E402
from kvlab.probes import correct  # noqa: E402
from kvlab.probes import generate as probes_for  # noqa: E402
from kvlab.runs import SHARDS, part, sha256, shared_prefix, windows  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW, MIN_WINDOW = 8192, 6144
MAX_NEW = 24
POLICIES = ["snapkv", "h2o", "tova", "knorm", "keydiff", "streaming_llm"]
BUDGETS = [512, 1024, 2048, 3072]
VARIANTS = ["published", "published_plus_prefix", "exempt"]
WORD_TYPES = ("file_line", "exception", "search_count")
VERIFY_WINDOWS = 3


def condition(variant: str, b: int, P: int) -> tuple[int, int]:
    """(entries kept per layer, exempt prefix length) for a variant at private budget b."""
    return {"published": (b, 0), "published_plus_prefix": (b + P, 0),
            "exempt": (b + P, P)}[variant]


def token_positions(offsets: np.ndarray, spans: list[tuple[int, int]]) -> list[list[int]]:
    """Token indices overlapping each character span."""
    return [np.nonzero((offsets[:, 0] < b) & (offsets[:, 1] > a))[0].tolist() for a, b in spans]


def mentions(kind: str, answer_: str, text: str) -> int:
    if kind in WORD_TYPES:
        return len(re.findall(rf"(?<![\w]){re.escape(answer_)}(?![\w])", text))
    return text.count(answer_)


def excluded_first_actions(wins: list[dict]) -> set[str]:
    """First commands shared by more than 10% of windows, which the task text gives away."""
    first = collections.Counter()
    for w in wins:
        for p in probes_for(w["win"], random.Random(w["row"])):
            if p.kind == "first_action":
                first[p.answer] += 1
    return {cmd for cmd, c in first.items() if c > 0.10 * len(wins)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--policies", default=None, help="comma-separated; default: all")
    ap.add_argument("--budgets", default=None, help="comma-separated; default: all")
    ap.add_argument("--part", default=None, help="k/n: every n-th window from the k-th")
    ap.add_argument("--limit", type=int, default=None, help="first N windows only")
    ap.add_argument("--test", action="store_true",
                    help="3 windows of the pilot shard, written to /tmp, to test the code")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    shard = "train-00001" if a.test else "train-00000"
    policies = a.policies.split(",") if a.policies else POLICIES
    budgets = [int(b) for b in a.budgets.split(",")] if a.budgets else BUDGETS
    variants = VARIANTS
    assert set(policies) <= set(POLICIES), policies
    tag = f"{a.model}_{'_'.join(policies)}" + (f"_part{a.part.replace('/', 'of')}"
                                               if a.part else "")
    out = Path(a.out or (Path("/tmp/exemption_test.jsonl") if a.test
                         else HERE / "results" / f"{tag}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not a.test:
        done = {json.loads(line)["row"] for line in out.read_text().splitlines() if line}
    else:
        out.unlink(missing_ok=True)

    M = Model(a.model)
    tok, dev = M.tok, M.m.device
    table = pq.read_table(SHARDS[shard])
    wins = windows(table, tok, WINDOW, MIN_WINDOW, end="observation",
                   renderer=M.renderer)
    p_exact, P = shared_prefix(wins)
    too_common = excluded_first_actions(wins)
    if a.test or a.limit:
        wins = wins[:3 if a.test else a.limit]
    wins = part(wins, a.part)
    header = {"preregistration_sha256": (None if a.test
                                         else sha256(HERE / "PREREGISTRATION.md")),
              "test": a.test, "data_file": SHARDS[shard].name,
              "data_sha256": sha256(SHARDS[shard]), "model": M.repo,
              "model_revision": M.revision,
              "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
              "torch": torch.__version__,
              "transformers": transformers.__version__, "kvpress": version("kvpress"),
              "policies": policies, "budgets": budgets, "variants": variants,
              "prefix_exact": p_exact, "prefix": P, "one_pass": True, "part": a.part,
              "windows": len(wins), "first_action_excluded": sorted(too_common)}
    out.with_suffix(".meta.json").write_text(json.dumps(header, indent=2) + "\n")
    print(json.dumps(header), flush=True)
    paths = sorted({path_for(p) for p in policies})

    t0 = time.time()
    with open(out, "a") as f:
        for k, w in enumerate(wins):
            if w["row"] in done:
                continue
            M.check(f"before row {w['row']}")
            win = w["win"]
            enc = tok(win.text, add_special_tokens=False, return_offsets_mapping=True)
            assert enc["input_ids"] == w["ids"]
            ids = torch.tensor([w["ids"]], device=dev)
            L = ids.shape[1]
            offsets = np.array(enc["offset_mapping"])
            rec = {"row": w["row"], "issue": w["issue"], "n_tokens": L,
                   "n_messages": win.n_messages, "probes": []}

            items = []
            for p in probes_for(win, random.Random(w["row"])):
                alone = M.alone(p.question)
                none = tok.decode(generate(M.m, prefill(M.m, torch.tensor([alone[:-1]], device=dev)),
                                           alone[-1:], len(alone) - 1, M.stop, MAX_NEW,
                                           one_pass=False))
                occ = token_positions(offsets, p.answer_spans)
                items.append({"p": p, "q": M.question(p.question), "occ": occ, "rec": {
                    "kind": p.kind, "question": p.question, "answer": p.answer,
                    "excluded": p.kind == "first_action" and p.answer in too_common,
                    "answer_tokens": len(occ[0]), "occurrences": len(occ),
                    "in_prefix": sum(1 for o in occ if o and max(o) < P),
                    "mentions": mentions(p.kind, p.answer, win.text),
                    "none": none, "none_ok": correct(p.kind, p.answer, none),
                    "full": {}, "eligible": {}, "conditions": []}})

            for path in paths:
                M.use(path)
                pol = [p for p in policies if path_for(p) == path]
                full, scores = scored_prefill(M.m, ids, pol)
                if k < VERIFY_WINDOWS:
                    for p in pol:
                        for b in budgets:
                            for v in variants:
                                verify(M.m, ids, full, scores, p, *condition(v, b, P))
                for it in items:                                    # full-cache baselines
                    r = tok.decode(generate(M.m, copy.deepcopy(full), it["q"], L, M.stop,
                                            MAX_NEW, one_pass=True))
                    ok = correct(it["p"].kind, it["p"].answer, r)
                    it["rec"]["full"][path] = {"reply": r, "ok": ok}
                    it["rec"]["eligible"][path] = (ok and not it["rec"]["none_ok"]
                                                   and not it["rec"]["excluded"])
                for p in pol:
                    elig = [it for it in items if it["rec"]["eligible"][path]]
                    if not elig:
                        continue
                    for b in budgets:
                        for v in variants:
                            budget, prefix = condition(v, b, P)
                            idx = kept_indices(full, scores, p, budget, prefix)
                            kept = {l: i[0] for l, i in idx.items()}
                            share = prefix_kept(idx, P)
                            for it in elig:
                                r = tok.decode(generate(M.m, gather(full, idx), it["q"], L,
                                                        M.stop, MAX_NEW, one_pass=True))
                                it["rec"]["conditions"].append({
                                    "policy": p, "variant": v, "budget": b,
                                    "slots_per_layer": budget, "prefix_kept": share, "reply": r,
                                    "ok": correct(it["p"].kind, it["p"].answer, r),
                                    "survival": survival(kept, it["occ"], L)})
                del full, scores
                torch.cuda.empty_cache()

            rec["probes"] = [it["rec"] for it in items]
            M.check(f"after row {w['row']}")              # never write a window computed corrupt
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  window {k + 1}/{len(wins)}  row {w['row']}  {L} tokens  "
                  f"{len(items)} probes  {time.time() - t0:.0f}s", flush=True)



if __name__ == "__main__":
    main()
