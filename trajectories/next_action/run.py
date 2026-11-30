"""The agent's next command after eviction, with the shared prefix counted once or not at all.
Each window ends at a command's output, and the next turn is generated greedily from the full
cache and from every compressed cache. Writes one JSON line per window, so a run resumes.
--pilot runs the go/no-go pilot on shard 00001, and --smoke runs two short windows on the CPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kvlab.actions import command, name  # noqa: E402
from kvlab.evict import (clear_masks, gather, generate, kept_indices,  # noqa: E402
                         kvzip_mask, kvzip_prefill, prefix_kept, scored_prefill, verify,
                         verify_kvzip)
from kvlab.model import Model, path_for  # noqa: E402
from kvlab.runs import SHARDS, part, sha256, shared_prefix, windows  # noqa: E402
from kvlab.swe_agent import messages  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW, MIN_WINDOW = 8192, 6144
MAX_NEW = 384                     # longer than 98% of the recorded agent's turns
POLICIES = ["snapkv", "h2o", "tova", "knorm", "keydiff", "streaming_llm", "kvzip"]
BUDGETS = [1024, 2048]
# published: b entries per layer, chosen by the policy over the whole window.
# published_plus_prefix: b + P entries chosen the same way, the same total as exempt.
# exempt: the P prefix entries always kept, plus b chosen by the policy over the rest.
VARIANTS = ["published", "published_plus_prefix", "exempt"]
PILOT = {"shard": "train-00001", "windows": 30, "policies": ["snapkv", "streaming_llm"]}
SMOKE = {"window": 2048, "min_window": 1600, "budgets": [128, 256], "max_new": 16, "windows": 2}
EARLY = {"window": 4096, "min_window": 3072, "budgets": [512, 1024]}   # Qwen2.5-1.5B only
VERIFY_WINDOWS = 3                # gathered caches checked against kvpress on each part's first 3


def condition(variant: str, b: int, P: int) -> tuple[int, int]:
    """(entries kept per layer, exempt prefix length) for a variant at private budget b."""
    return {"published": (b, 0), "published_plus_prefix": (b + P, 0),
            "exempt": (b + P, P)}[variant]


def kvzip_conditions(M, ids, full, budgets, P, prompt, max_new, check: bool) -> list[dict]:
    """KVzip's replies. Its masks keep entries in place, so each reply decodes from a copy of the
    full cache, and the masks are cleared before anything else runs."""
    L = ids.shape[1]
    kfull, scores = kvzip_prefill(M.m, ids)
    for a, b in zip(full.layers, kfull.layers):
        if not (torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)):
            raise RuntimeError("KVzip's reconstruction passes changed the cache")
    out = []
    for b in budgets:
        for v in VARIANTS:
            budget, prefix = condition(v, b, P)
            if check and not prefix:
                verify_kvzip(M.m, ids, scores, budget, P)
            try:
                share = kvzip_mask(M.m, scores, budget, P, exempt=prefix > 0)
                r = generate(M.m, copy.deepcopy(kfull), prompt, L, M.stop, max_new)
            finally:
                clear_masks(M.m)
            out.append({"policy": "kvzip", "variant": v, "budget": b,
                        "slots_per_layer": budget, "prefix_kept": share,
                        "reply": M.tok.decode(r), "n_new": len(r)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--pilot", action="store_true", help="the go/no-go pilot on shard 00001")
    ap.add_argument("--smoke", action="store_true", help="two short windows on the CPU")
    ap.add_argument("--policies", default=None, help="comma-separated; default: all")
    ap.add_argument("--part", default=None, help="k/n: every n-th window from the k-th")
    ap.add_argument("--limit", type=int, default=None, help="first N windows only")
    ap.add_argument("--early", action="store_true",
                    help="the early cuts: 4,096-token windows, budgets 512 and 1,024")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    shard = PILOT["shard"] if a.pilot or a.smoke else "train-00000"
    policies = (PILOT["policies"] if a.pilot
                else a.policies.split(",") if a.policies else POLICIES)
    assert set(policies) <= set(POLICIES), policies
    window, min_window, budgets, max_new = WINDOW, MIN_WINDOW, BUDGETS, MAX_NEW
    if a.early:
        window, min_window, budgets = EARLY["window"], EARLY["min_window"], EARLY["budgets"]
    limit = PILOT["windows"] if a.pilot else a.limit
    if a.smoke:
        window, min_window, budgets, max_new = (SMOKE["window"], SMOKE["min_window"],
                                                SMOKE["budgets"], SMOKE["max_new"])
        limit = SMOKE["windows"]
    tag = "pilot" if a.pilot else f"{a.model}_{'early_' if a.early else ''}{'_'.join(policies)}"
    if a.part:
        tag += "_part" + a.part.replace("/", "of")
    folder = (HERE / "pilot" if a.pilot else Path("/tmp") if a.smoke
              else HERE / "results_early" if a.early else HERE / "results")
    out = Path(a.out or folder / f"{'smoke_' if a.smoke else ''}{tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["row"] for line in out.read_text().splitlines() if line}

    M = (Model(a.model, device="cpu", dtype=torch.float32) if a.smoke else Model(a.model))
    tok, dev = M.tok, M.m.device
    table = pq.read_table(SHARDS[shard])
    wins = windows(table, tok, window, min_window, end="observation", renderer=M.renderer)
    p_exact, P = shared_prefix(wins)
    first = wins[0]["win"]
    sys_end = max(s.end for s in first.spans if s.message == 0)
    assert P >= len(tok(first.text[:sys_end], add_special_tokens=False)["input_ids"]), \
        "the shared prefix must cover the whole system prompt"
    if limit:
        wins = wins[:limit]
    wins = part(wins, a.part)
    prereg = HERE / "PREREGISTRATION.md"
    header = {"preregistration_sha256": None if a.pilot or a.smoke else sha256(prereg),
              "pilot": a.pilot, "smoke": a.smoke, "data_file": SHARDS[shard].name,
              "data_sha256": sha256(SHARDS[shard]), "model": M.repo,
              "model_revision": M.revision,
              "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
              "torch": torch.__version__,
              "transformers": transformers.__version__, "kvpress": version("kvpress"),
              "policies": policies, "budgets": budgets, "variants": VARIANTS,
              "window": window, "min_window": min_window, "prefix_exact": p_exact,
              "prefix": P, "max_new": max_new, "part": a.part, "windows": len(wins)}
    out.with_suffix(".meta.json").write_text(json.dumps(header, indent=2) + "\n")
    print(json.dumps(header), flush=True)
    paths = sorted({path_for(p) for p in policies})
    prompt = M.reply_header()

    t0 = time.time()
    with open(out, "a") as f:
        for k, w in enumerate(wins):
            if w["row"] in done:
                continue
            M.check(f"before row {w['row']}")
            ids = torch.tensor([w["ids"]], device=dev)
            L = ids.shape[1]
            shown = messages(table.column("trajectory")[w["row"]].as_py())[:w["win"].n_messages]
            rec = {"row": w["row"], "issue": w["issue"], "n_tokens": L,
                   "n_messages": w["win"].n_messages, "recorded": w["win"].next_message,
                   "earlier": [name(command(m["content"])) for m in shown
                               if m["role"] == "assistant"],
                   "full": {}, "conditions": []}
            for path in paths:
                M.use(path)
                pol = [p for p in policies if path_for(p) == path and p != "kvzip"]
                full, scores = scored_prefill(M.m, ids, pol)
                if k < VERIFY_WINDOWS:
                    for p in pol:
                        for b in budgets:
                            for v in VARIANTS:
                                verify(M.m, ids, full, scores, p, *condition(v, b, P))
                base = generate(M.m, copy.deepcopy(full), prompt, L, M.stop, max_new)
                rec["full"][path] = {"reply": tok.decode(base), "n_new": len(base)}
                for p in pol:
                    for b in budgets:
                        for v in VARIANTS:
                            budget, prefix = condition(v, b, P)
                            idx = kept_indices(full, scores, p, budget, prefix)
                            r = generate(M.m, gather(full, idx), prompt, L, M.stop, max_new)
                            rec["conditions"].append({
                                "policy": p, "variant": v, "budget": b,
                                "slots_per_layer": budget, "prefix_kept": prefix_kept(idx, P),
                                "reply": tok.decode(r), "n_new": len(r)})
                if path == "sdpa" and "kvzip" in policies:
                    rec["conditions"] += kvzip_conditions(M, ids, full, budgets, P, prompt,
                                                          max_new, check=k < VERIFY_WINDOWS)
                del full, scores
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            M.check(f"after row {w['row']}")              # never write a window computed corrupt
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  window {k + 1}/{len(wins)}  row {w['row']}  {L} tokens  "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
