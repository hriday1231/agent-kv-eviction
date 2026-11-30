# Retention with the shared prefix charged once: pre-registration

Written 2026-10-20 and approved by Hriday on 2026-10-21, before any condition ran on the
reported data. The run script records this file's SHA-256 in every output.

**What was known before writing it.** The retention study (`../retention/`, 2026-10-12) ran the
published policies on the same data shard with a slightly different window rule and is fully
known; it shaped this design. Its probes, eligibility rule and survival measure are reused
unchanged. The next-action pilot ran on a different shard (`train-00001`) and touched none of this
experiment's data. Nothing in this design has been run on shard `train-00000` with the windows
below.

## Why

A serving engine with prefix caching (vLLM, SGLang) stores the prompt prefix that every session
shares once, in blocks that stay resident while sessions use them. Every SWE-agent session opens
with the same system prompt and tool documentation, so for agents that prefix is large. Evicting a
shared entry from one session frees no memory. In kvpress, the implementation used here, the
entries a session keeps are gathered into that session's own cache, so a published policy spends
part of each session's budget on copies of entries that are already resident for free.

## Accounting

- **P**, the shared prefix: the longest common token prefix of all windows, rounded down to whole
  16-token blocks, since a paged cache shares only whole blocks. For Qwen2.5 it is 1,136 tokens
  (exactly 1,147): the system prompt with all tool documentation, and the fixed first words of the
  task message, up to `ISSUE:`.
- **s**, bytes per entry: 2 (key and value) x KV heads x head size x 2 bytes, per layer.
- With N sessions sharing the prefix, per-session memory is b x s + P x s / N for a session that
  keeps b private entries per layer.

Three variants of every policy, at private budget b:

| variant | entries kept per layer | chosen how |
|---|---|---|
| `published(b)` | b | the policy over the whole window, as published |
| `published(b+P)` | b + P | the same, with a budget P larger |
| `exempt(b)` | b + P | all P prefix entries, plus b chosen by the policy over the rest |

Two comparisons follow. **Shared prefix (prefix cached, any N):** `exempt(b)` and `published(b)`
cost the same per-session memory, b x s + P x s / N, because the prefix is resident either way and
a published policy's kept prefix entries are copies. An engine that let sessions mask shared
blocks without copying would make `published(b)` cheaper by its kept prefix entries; measure 4
below reports that amount. **No sharing (no prefix cache):** `exempt(b)`
and `published(b+P)` keep the same number of entries. Because every policy here keeps the top-k of
a fixed score, `exempt(b)` keeps a superset of what `published(b)` keeps.

## Contexts, probes, eligibility

- `nebius/SWE-agent-trajectories`, revision `68195a14`, file `train-00000-of-00012.parquet`; one
  trajectory per issue drawn as in the census and the retention study.
- **Window:** the longest run of whole messages from the start of the trajectory that fits in 8,192
  tokens **and ends with an observation that the agent's next action follows**; at least 6,144
  tokens. The next-action experiment uses the same windows.
- **Probes, exclusions and eligibility:** exactly as in the retention study (`kvlab/probes.py`).
  A probe is a **prefix probe** if every occurrence of its answer lies inside the first P tokens
  (in practice, tool signatures) and a **private probe** otherwise.

## Eviction and decoding

- **Models:** Qwen2.5-1.5B-Instruct (revision `989aa79`) with every budget below; Qwen2.5-7B-Instruct
  (`a09a354`) and Llama-3.1-8B-Instruct (`0e9e39f`) at b = 1,024 and 2,048 only, to fit the compute
  budget; Qwen2.5-14B-Instruct (`cf98f3b`) with SnapKV, H2O and StreamingLLM at b = 1,024 and 2,048,
  if time allows. All in bf16. Llama renders the trajectories with its own chat template
  (`kvlab.swe_agent.render_chat`), so its windows are cut at 8,192 of its own tokens and its P is the
  longest common prefix of its own windows; probes are generated from the same rules.
- **Policies** (kvpress 0.5.5): SnapKV, ObservedAttention (H2O), TOVA, Knorm, KeyDiff (kvpress's
  one-shot form), StreamingLLM. Exemption uses kvpress's own idiom for entries that must survive (a
  score above every other one); StreamingLLM keeps the prefix as its sink. PyramidKV is not run: its
  per-layer budgets would need a separate rule for the prefix.
- **Budgets:** b = 512, 1,024, 2,048, 3,072, all three variants.
- **One prefill per window and numerical path**, every policy's scores taken from it; each
  condition's cache is gathered from the full cache. On each part's first 3 windows every gathered
  cache is checked bit for bit against the cache kvpress itself produces, and the run stops on any
  difference.
- **Question unseen**, fed in one forward pass at its true positions; greedy reply, at most 24
  tokens. Every condition's layers hold equal numbers of entries, which one-pass feeding requires.
  Full-cache baselines are fed the same way, on the same attention implementation (SDPA, or eager
  for H2O).
- **Integrity:** the GPU canary of the retention study before and after every window.

## Measures, all reported per policy, variant and budget

1. **Retention** of prefix probes and of private probes, separately.
2. **Prefix entries kept:** the share of the P prefix positions each `published` condition keeps,
   averaged over layers and KV heads.
3. **Answer survival** (whole, any), as in the retention study.

## What is estimated, and the expected direction

No single pass/fail test: this is a measurement. Each quantity below is reported with a 95%
interval from 2,000 bootstrap resamples of windows (seed 0), differences paired by probe.

1. **Primary.** Shared prefix: `exempt(b)` minus `published(b)` in private-probe retention, per policy
   and budget. Expected to be zero or positive, since the exempt cache is a superset. A negative
   difference would mean that adding the shared prefix back hurts the private part, and it would be
   reported as the main finding.
2. The same difference for prefix probes.
3. No sharing: `exempt(b)` minus `published(b+P)` in private-probe and prefix-probe retention. This is
   what exemption costs when the prefix is not shared.
4. The share of prefix entries each published policy keeps, per budget.
5. **Replication:** retention by probe type under `published(b)` with SnapKV, on these windows,
   against the retention study's primary result, with its permutation test repeated unchanged.

Probe types with fewer than 20 eligible probes are reported descriptively.
