# The agent's next action under eviction: pre-registration

Written 2026-10-20 and approved by Hriday on 2026-10-21, before any condition ran on the
reported data. The run script records this file's SHA-256 in every output.

**What was known before writing it.** The retention study (`../retention/`) on this data shard is
fully known. A go/no-go pilot of this design ran on a different shard (`train-00001`, 30 windows,
SnapKV and StreamingLLM only), recorded in [`pilot/`](pilot/); its result is summarized at the end
of this file. Nothing in this design has been run on shard `train-00000`.

## Why

Retention asks whether one fact survives eviction. An agent needs to keep acting correctly, and
asking about the tool documentation after protecting it would be circular. The non-circular test
is what the agent does next: whether its next command, generated from a compressed cache, is the
one it issues with the full cache, and whether it is a call SWE-agent can run at all.

## Windows and conditions

- The windows of the exemption experiment (`../exemption/PREREGISTRATION.md`): one per issue, the
  longest run of whole messages that fits in 8,192 tokens and ends with an observation the agent's
  next action follows, at least 6,144 tokens.
- The same accounting and variants: `published(b)`, `published(b+P)` and `exempt(b)`, with P the
  shared prefix (1,136 tokens for Qwen2.5).
- **Policies:** SnapKV, H2O, TOVA, Knorm, KeyDiff, StreamingLLM, and KVzip, which scores entries by
  reconstructing the context and never sees what follows it. kvpress applies KVzip by masking
  entries in place, with different numbers kept per layer and head; its budget is the average per
  layer and head, its masks are checked against kvpress's own on each part's first 3 windows, and
  exemption gives the prefix positions a score above every other one. **Budgets:** b = 1,024 and
  2,048.
- **Models:** Qwen2.5-1.5B-Instruct (`989aa79`), Qwen2.5-7B-Instruct (`a09a354`) and
  Llama-3.1-8B-Instruct (`0e9e39f`), bf16, every policy and budget. Llama renders the trajectories
  with its own chat template, so its windows and its P come from its own tokens.

## Generation

The assistant's turn header is appended to the window, and the reply is generated greedily from
true positions, at most 384 tokens (longer than 98% of the recorded agent's turns), stopping at
the end-of-turn token. The full-cache reply is generated the same way on the same attention
implementation. Gathered caches are checked bit for bit against kvpress on each part's first 3
windows; the GPU canary guards every window.

## Measures

From SWE-agent's own system prompt (`kvlab/actions.py`):

- **Command:** the content of the reply's last fenced block, the one SWE-agent runs.
- **Exact agreement:** the command equals the full-cache command, after stripping surrounding
  whitespace. **Name agreement:** the first word is the same (`open`, `edit`, `python`, ...).
- **Valid call:** exactly one fenced block, and either a documented command whose arguments match
  its signature in number and type, or one line of a non-interactive shell command. 98.8% of the
  recorded agent's own turns pass this check.
- A window counts only if its full-cache reply issues a command.
- **First use:** the full-cache command is a documented command the window shows no earlier use
  of, so the model can learn its syntax only from the documentation.

**Early cuts (Qwen2.5-1.5B only).** A second set of windows, cut at 4,096 tokens (at least 3,072)
by the same rule, where the agent has shown fewer of its commands, with b = 512 and 1,024. The
pilot rule below asked for this set.

## What is estimated

All differences are paired by window; intervals are 95%, from 2,000 bootstrap resamples of windows
(seed 0).

1. **Primary.** Shared prefix: `exempt(b)` minus `published(b)` in the valid-call rate, averaged over
   the seven policies within each window, at b = 1,024 and 2,048, for Qwen2.5-1.5B on the 8,192-token
   windows. **Supported if the lower bound of the interval is above zero at both budgets.** The
   same test is reported, without a separate decision, for Qwen2.5-7B and Llama-3.1-8B.
2. The same difference in exact and name agreement, and per policy.
3. No sharing: `exempt(b)` minus `published(b+P)`, every measure.
4. The first-use stratum and the early cuts: the differences above, reported descriptively.
5. Descriptive: the full-cache reply's valid-call rate and its agreement with the action the
   recorded agent took; the share of replies that reach the 384-token cap.

## Pilot result (shard `train-00001`, 30 windows, run 2026-10-20 on an RTX 6000 Ada)

Written before this design was fixed: if keeping the prefix moved next-command agreement by less
than about 3 points, the experiment would add early cuts and a first-use stratum, and the paper
would center on accounting and capacity. With the full cache, 93% of replies issued a command and
80% were valid calls; 28 windows counted, 4 of them first-use windows.

| exempt(b) minus | SnapKV 1,024 | SnapKV 2,048 | StreamingLLM 1,024 | StreamingLLM 2,048 |
|---|---|---|---|---|
| published(b), exact agreement | -0.04 | +0.04 | +0.04 | -0.07 |
| published(b), name agreement | +0.07 | -0.04 | +0.04 | +0.04 |
| published(b), valid calls | +0.18 | +0.14 | +0.32 | +0.11 |
| published(b+P), exact agreement | -0.14 | -0.11 | -0.04 | -0.18 |
| published(b+P), valid calls | +0.21 | +0.07 | -0.14 | +0.07 |

Agreement moved by less than 3 points on average, so by the rule above the early cuts and the
first-use stratum were added and agreement is reported as it is. The valid-call rate moved in the
same direction in all four shared-prefix comparisons, which is why it became the primary measure.
Every interval above was wide at 28 windows; `pilot/summary.json` has them.
