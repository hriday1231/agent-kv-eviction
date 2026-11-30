"""Next-command agreement and validity per condition, and the paired gain from keeping the prefix.
Each condition is compared with the full-cache reply on its own numerical path, and a window
counts only if that reply issues a command. Intervals are 95%, from 2,000 resamples, seed 0.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kvlab.actions import documented, judge  # noqa: E402
from kvlab.model import path_for  # noqa: E402
from kvlab.runs import SHARDS  # noqa: E402

HERE = Path(__file__).resolve().parent
B, SEED = 2000, 0


def load(folder: Path, pattern: str) -> list[dict]:
    recs = {}
    for f in sorted(folder.glob(pattern + ".jsonl")):
        for line in f.read_text().splitlines():
            if line:
                r = json.loads(line)
                recs.setdefault(r["row"], {**r, "conditions": []})
                recs[r["row"]]["conditions"] += r["conditions"]
                recs[r["row"]]["full"].update(r["full"])
    return list(recs.values())


def boot(values: np.ndarray) -> tuple[float, float, float]:
    """Mean of per-window values and its bootstrap interval."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(values), size=(B, len(values)))
    means = values[idx].mean(axis=1)
    return (round(float(values.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--results", default=None)
    ap.add_argument("--model", default=None, help="only this model's result files")
    a = ap.parse_args()
    folder = Path(a.results) if a.results else HERE / ("pilot" if a.pilot else "results")
    pattern = f"{a.model}_*" if a.model else "*"
    recs = load(folder, pattern)
    max_new = {json.loads(m.read_text())["max_new"] for m in folder.glob(pattern + ".meta.json")}
    assert len(max_new) == 1, f"runs with different generation caps: {max_new}"
    max_new = max_new.pop()
    system = pq.read_table(SHARDS["train-00000"], columns=["trajectory"]).column(
        "trajectory")[0].as_py()[0]["system_prompt"]
    docs = documented(system)

    # Per window: the reference command on each path, and whether its command is a first use.
    rows = {}
    for r in recs:
        ref = {path: judge(v["reply"], docs) for path, v in r["full"].items()}
        rows[r["row"]] = {"ref": ref, "earlier": set(r["earlier"]), "recorded": judge(
            r["recorded"] or "", docs), "conds": r["conditions"],
            "capped": {path: v["n_new"] >= max_new for path, v in r["full"].items()}}
    out = {"windows": len(rows), "full": {}, "conditions": {}, "paired": {}}

    for path in sorted({p for v in rows.values() for p in v["ref"]}):
        refs = [v["ref"][path] for v in rows.values() if path in v["ref"]]
        rec_ok = [v for v in rows.values() if path in v["ref"] and v["ref"][path]["command"]
                  and v["recorded"]["command"]]
        out["full"][path] = {
            "windows": len(refs),
            "issues_a_command": round(np.mean([j["command"] is not None for j in refs]), 4),
            "valid": round(np.mean([j["valid"] for j in refs]), 4),
            "hit_cap": round(float(np.mean(
                [v["capped"][path] for v in rows.values() if path in v["capped"]])), 4),
            "same_name_as_recorded": round(np.mean(
                [v["ref"][path]["name"] == v["recorded"]["name"] for v in rec_ok]), 4),
            "same_command_as_recorded": round(np.mean(
                [v["ref"][path]["command"] == v["recorded"]["command"] for v in rec_ok]), 4),
            "first_use": int(sum(1 for v in rows.values() if path in v["ref"]
                                 and v["ref"][path]["name"] in docs
                                 and v["ref"][path]["name"] not in v["earlier"]))}

    # Per condition: exact and same-name agreement with the full cache, and validity.
    per = collections.defaultdict(dict)       # (policy, variant, budget) -> row -> measures
    for row, v in rows.items():
        for c in v["conds"]:
            ref = v["ref"][path_for(c["policy"])]
            if ref["command"] is None:
                continue
            j = judge(c["reply"], docs)
            per[(c["policy"], c["variant"], c["budget"])][row] = {
                "exact": j["command"] == ref["command"], "name": j["name"] == ref["name"],
                "valid": j["valid"], "capped": c["n_new"] >= max_new,
                "first_use": ref["name"] in docs and ref["name"] not in v["earlier"]}
    for (p, var, b), m in sorted(per.items()):
        key = f"{p}|{var}|{b}"
        vals = list(m.values())
        out["conditions"][key] = {
            "windows": len(vals),
            "hit_cap": round(float(np.mean([x["capped"] for x in vals])), 4),
            **{k: boot(np.array([x[k] for x in vals], dtype=float))
               for k in ("exact", "name", "valid")},
            "exact_first_use": boot(np.array([x["exact"] for x in vals if x["first_use"]],
                                             dtype=float)) if any(x["first_use"] for x in vals)
            else None}

    # Paired by window: exempt minus each published variant, same policy and budget.
    for (p, var, b), m in sorted(per.items()):
        if var != "exempt":
            continue
        for other in ("published", "published_plus_prefix"):
            o = per.get((p, other, b), {})
            common = sorted(set(m) & set(o))
            if not common:
                continue
            for k in ("exact", "name", "valid"):
                d = np.array([m[r][k] - o[r][k] for r in common], dtype=float)
                out["paired"][f"{p}|{b}|exempt-{other}|{k}"] = boot(d)

    # Pre-registered primary: exempt(b) minus published(b) in the valid-call rate, averaged over
    # every policy within each window, with the interval taken over windows. Supported if the
    # lower bound is above zero at every budget.
    policies = sorted({p for p, _, _ in per})
    out["primary"] = {}
    for b in sorted({b for _, _, b in per}):
        rows = None
        for p in policies:
            both = set(per.get((p, "exempt", b), {})) & set(per.get((p, "published", b), {}))
            rows = both if rows is None else rows & both
        if not rows:
            continue
        d = np.array([np.mean([per[(p, "exempt", b)][r]["valid"] - per[(p, "published", b)][r]["valid"]
                               for p in policies]) for r in sorted(rows)], dtype=float)
        out["primary"][str(b)] = {"policies": policies, "windows": len(d), "valid_diff": boot(d)}
    if out["primary"]:
        out["primary_supported"] = all(v["valid_diff"][1] > 0 for v in out["primary"].values())

    # Estimates 2-4 of the pre-registration: every measure averaged over the policies within each
    # window, as in the primary, against both published variants. The first-use stratum keeps the
    # windows whose full-cache command is a first use on every attention path.
    out["averaged"], out["averaged_first_use"], out["averaged_levels"] = {}, {}, {}
    for b in sorted({b for _, _, b in per}):
        for other in ("published", "published_plus_prefix"):
            common = None
            for p in policies:
                both = set(per.get((p, "exempt", b), {})) & set(per.get((p, other, b), {}))
                common = both if common is None else common & both
            if not common:
                continue
            # Levels on the same windows as the exempt-published difference.
            if other == "published":
                for var in ("published", "exempt"):
                    for k in ("exact", "valid"):
                        lv = np.array([np.mean([per[(p, var, b)][r][k] for p in policies])
                                       for r in sorted(common)], dtype=float)
                        out["averaged_levels"][f"{var}|{k}|{b}"] = {"windows": len(lv), "level": boot(lv)}
            first = {r for r in common if all(per[(p, "exempt", b)][r]["first_use"] for p in policies)}
            for part, keep in (("averaged", common), ("averaged_first_use", first)):
                for k in ("exact", "name", "valid"):
                    if not keep:
                        continue
                    d = np.array([np.mean([per[(p, "exempt", b)][r][k] - per[(p, other, b)][r][k]
                                           for p in policies]) for r in sorted(keep)], dtype=float)
                    out[part][f"exempt-{other}|{k}|{b}"] = {"windows": len(d), "diff": boot(d)}

    print(json.dumps(out, indent=1))
    name = f"summary_{a.model}.json" if a.model else "summary.json"
    (folder / name).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
