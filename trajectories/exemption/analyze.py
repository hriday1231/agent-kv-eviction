"""Pre-registered analysis of the recall runs, with no GPU. Reads every results/*.jsonl,
writes the summary file and prints every pre-registered quantity.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUDGETS = [512, 1024, 2048, 3072]
POLICIES = ["snapkv", "h2o", "tova", "knorm", "keydiff", "streaming_llm"]
TYPES = ["tool_signature", "file_line", "exception", "search_count", "edit_error",
         "first_action", "status_dir"]
MIN_ELIGIBLE, RESAMPLES, SEED = 20, 2000, 0


def path_for(policy: str) -> str:
    return "eager" if policy == "h2o" else "sdpa"


def load(res: Path, pattern: str = "*"):
    """One record per probe, keyed by (row, kind), merged over output files."""
    probes, checks = {}, {"full_reply_compared": 0, "full_reply_mismatches": 0}
    prefix_share = defaultdict(list)          # (policy, variant, budget) -> per-window share
    for fn in sorted(res.glob(pattern + ".jsonl")):
        for line in fn.read_text().splitlines():
            w = json.loads(line)
            seen = set()
            for p in w["probes"]:
                key = (w["row"], p["kind"])
                rec = probes.setdefault(key, {
                    "row": w["row"], "kind": p["kind"],
                    "prefix": p["occurrences"] > 0 and p["in_prefix"] == p["occurrences"],
                    "full": {}, "eligible": {}, "cond": {}})
                for path, v in p["full"].items():
                    if path in rec["full"]:
                        checks["full_reply_compared"] += 1
                        checks["full_reply_mismatches"] += rec["full"][path] != v["reply"]
                    rec["full"][path] = v["reply"]
                    rec["eligible"][path] = p["eligible"][path]
                for c in p["conditions"]:
                    k = (c["policy"], c["variant"], c["budget"])
                    rec["cond"][k] = c["ok"]
                    if k not in seen:
                        prefix_share[k].append(c["prefix_kept"])
                        seen.add(k)
    return list(probes.values()), checks, prefix_share


def cluster_boot(values: np.ndarray, rows: np.ndarray) -> list[float]:
    """Mean and 95% interval, resampling windows."""
    uniq, inv = np.unique(rows, return_inverse=True)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(RESAMPLES):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        means.append((w * values).sum() / w.sum())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(values.mean()), 4), round(float(lo), 4), round(float(hi), 4)]


def table(probes, policy, variant, budget, which):
    sel = [p for p in probes if p["eligible"].get(path_for(policy))
           and (policy, variant, budget) in p["cond"] and p["prefix"] == (which == "prefix")]
    return (np.array([p["cond"][(policy, variant, budget)] for p in sel], dtype=float),
            np.array([p["row"] for p in sel]))


def paired(probes, policy, a, b, budget, which):
    sel = [p for p in probes if p["eligible"].get(path_for(policy))
           and (policy, a, budget) in p["cond"] and (policy, b, budget) in p["cond"]
           and p["prefix"] == (which == "prefix")]
    if not sel:
        return None
    d = np.array([p["cond"][(policy, a, budget)] - p["cond"][(policy, b, budget)] for p in sel],
                 dtype=float)
    return {"n": len(sel), "diff": cluster_boot(d, np.array([p["row"] for p in sel]))}


def replication(probes) -> dict:
    """Whether recall of published SnapKV depends on the kind of question (a permutation test)."""
    keep = [p for p in probes if p["eligible"].get("sdpa")
            and all(("snapkv", "published", b) in p["cond"] for b in BUDGETS)]
    types = np.array([p["kind"] for p in keep])
    counts = {t: int((types == t).sum()) for t in TYPES}
    included = [t for t in TYPES if counts[t] >= MIN_ELIGIBLE]
    m = np.isin(types, included)
    ok = np.array([[p["cond"][("snapkv", "published", b)] for b in BUDGETS] for p in keep],
                  dtype=float)[m]
    types, rows = types[m], np.array([p["row"] for p in keep])[m]

    def ss(t_):
        overall = ok.mean(0)
        return float(sum((t_ == t).sum() * ((ok[t_ == t].mean(0) - overall) ** 2).sum()
                         for t in included))

    observed = ss(types)
    rng = np.random.default_rng(SEED)
    groups = [np.nonzero(rows == r)[0] for r in np.unique(rows)]
    exceed = 0
    for _ in range(RESAMPLES):
        perm = types.copy()
        for g in groups:
            if len(g) > 1:
                perm[g] = types[rng.permutation(g)]
        exceed += ss(perm) >= observed - 1e-12
    return {"eligible_by_type": counts, "included": included, "statistic": round(observed, 4),
            "p_value": round((1 + exceed) / (1 + RESAMPLES), 5),
            "retention_by_type": {t: [round(float(x), 4) for x in ok[types == t].mean(0)]
                                  for t in included}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--model", default=None, help="only this model's result files")
    a = ap.parse_args()
    probes, checks, share = load(Path(a.results), f"{a.model}_*" if a.model else "*")
    if checks["full_reply_mismatches"]:
        raise SystemExit(f"full-cache baselines differ between runs: {checks}")
    out = {"checks": checks, "retention": {}, "paired": {}, "prefix_kept": {}}
    for policy in POLICIES:
        for budget in BUDGETS:
            for which in ("prefix", "private"):
                for variant in ("published", "published_plus_prefix", "exempt"):
                    ok, rows = table(probes, policy, variant, budget, which)
                    if len(ok):
                        out["retention"][f"{policy}|{variant}|{budget}|{which}"] = {
                            "n": len(ok), "retention": cluster_boot(ok, rows)}
                for other in ("published", "published_plus_prefix"):
                    r = paired(probes, policy, "exempt", other, budget, which)
                    if r:
                        out["paired"][f"{policy}|{budget}|{which}|exempt-{other}"] = r
            for variant in ("published", "published_plus_prefix"):
                v = share.get((policy, variant, budget))
                if v:
                    out["prefix_kept"][f"{policy}|{variant}|{budget}"] = round(float(np.mean(v)), 4)
    out["replication"] = replication(probes)
    print(json.dumps(out, indent=1))
    name = f"summary_{a.model}.json" if a.model else "summary.json"
    (Path(a.results) / name).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
