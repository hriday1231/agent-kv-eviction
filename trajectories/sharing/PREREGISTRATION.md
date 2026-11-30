# What an agent session holds: pre-registration

Written 2026-10-20 and approved by Hriday on 2026-10-21, before the measurement ran on the
reported data. Descriptive, no decision rule. The script records this file's SHA-256 in its output.

**What was known before writing it.** The density census (`../census/`) measured the share of
tokens per segment type on full trajectories, and found that 79% of file-view tokens re-show files
already viewed. While planning, one CPU pass over the census trajectories estimated that about
half of each session's private history repeats lines already in its context. That pass used an
informal rule; this file fixes the rule before the measurement is reported.

## Contexts

The 215 windows of the exemption and next-action experiments (`kvlab/runs.py`, end at an
observation, 6,144 to 8,192 tokens), rendered for Qwen2.5, and, for growth, the full trajectories
those windows come from.

## Measures

1. **Shared prefix.** P, the longest common token prefix of all windows rounded down to 16-token
   blocks, as a share of each window's tokens.
2. **Composition.** The share of each window's tokens in each segment type (`kvlab/swe_agent.py`),
   private part only.
3. **Repetition.** A line of the private part is *repeated* if, after stripping surrounding
   whitespace, it is at least 8 characters long and an identical line occurs earlier in the
   window. The repeated share is the share of private tokens that start inside a repeated line;
   reported pooled over windows, as the mean per window, and per segment type.
4. **Growth.** Over the full trajectories, the token length at each step, and the share of the
   context the shared prefix makes up at 8k, 16k and 32k tokens.

All shares come with 95% intervals from 2,000 bootstrap resamples of windows (seed 0).
