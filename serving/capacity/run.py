"""Sessions per GPU, from the KV-cache capacity that vLLM allocates with prefix caching on.
Runs in its own environment, since vLLM pins its own torch. --prefix is the shared prefix
P in this model's tokens, from the eviction runs' .meta.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kvlab.model import MODELS  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW = 8192          # tokens of context per session, as in the eviction experiments
REPLY = 384            # room each session needs for the turn it generates
BUDGETS = [512, 1024, 2048, 3072]
KV_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def kv_capacity(repo: str, revision: str, utilization: float, timeout: int = 1800) -> tuple[int, list]:
    """Tokens of KV cache vLLM allocates for this model on this GPU, and the startup log."""
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", repo,
           "--revision", revision, "--dtype", "bfloat16", "--max-model-len", "16384",
           "--gpu-memory-utilization", str(utilization), "--enable-prefix-caching",
           "--port", "8123"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log, tokens, t0 = [], None, time.time()
    try:
        for line in proc.stdout:
            log.append(line.rstrip())
            m = KV_LINE.search(line)
            if m:
                tokens = int(m.group(1).replace(",", ""))
                break
            if time.time() - t0 > timeout or proc.poll() is not None:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    if tokens is None:
        raise SystemExit("vLLM did not report its KV cache size:\n" + "\n".join(log[-40:]))
    return tokens, log


def sessions(C: int, P: int) -> dict:
    """Sessions per GPU. With the prefix shared, each session pays only for its own entries,
    and without sharing, every session pays for everything it keeps."""
    out = {"full_cache": {"shared_prefix": (C - P) // (WINDOW - P + REPLY),
                          "no_sharing": C // (WINDOW + REPLY)}}
    for b in BUDGETS:
        out[f"b={b}"] = {
            "exempt(b) or published(b), shared prefix": (C - P) // (b + REPLY),
            "published(b+P), no sharing": C // (b + P + REPLY),
            "published(b), no sharing": C // (b + REPLY)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--prefix", type=int, required=True)
    ap.add_argument("--utilization", type=float, default=0.9)
    a = ap.parse_args()
    import torch                                    # the vLLM environment's own torch

    repo, revision, _ = MODELS[a.model]
    C, log = kv_capacity(repo, revision, a.utilization)
    gpu = torch.cuda.get_device_properties(0)
    rec = {"model": repo, "model_revision": revision, "gpu": gpu.name,
           "gpu_memory_gib": round(gpu.total_memory / 2**30, 1), "vllm": version("vllm"),
           "gpu_memory_utilization": a.utilization, "kv_capacity_tokens": C,
           "prefix": a.prefix, "window": WINDOW, "reply": REPLY,
           "sessions_per_gpu": sessions(C, a.prefix)}
    print(json.dumps(rec, indent=1))
    out = HERE / "results" / f"{a.model}_{gpu.name.replace(' ', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    out.with_suffix(".log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
