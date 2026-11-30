# Pilot

The pilot ran once, before the main experiments, to decide whether the next-command test can show
anything at this model size. It uses a different file of the dataset (`train-00001`) from every
reported experiment (`train-00000`), so no design decision was made on the data the paper reports.

- 30 windows, ending at the output of a command.
- Qwen2.5-1.5B-Instruct, SnapKV and StreamingLLM, budgets of 1,024 and 2,048, and the three
  variants `published(b)`, `published(b+P)` and `exempt(b)`.
- The rule was written before it ran. If keeping the prefix moves same-command agreement by less
  than about 3 points, the main experiment adds earlier windows and first-use windows. It moved
  by less, so the main experiment added both, and the share of valid calls became the main measure.

```bash
python trajectories/next_action/run.py --pilot
python trajectories/next_action/analyze.py --pilot
```

The file `pilot.jsonl` holds every reply, and `summary.json` holds the measures.
