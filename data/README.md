# Data

Nothing in `raw/` is committed. Every file is downloaded by
[`trajectories/fetch_data.py`](../trajectories/fetch_data.py) at a pinned dataset revision, and
its SHA-256 is recorded in [`manifest.json`](manifest.json) and checked on every later fetch.

```bash
python trajectories/fetch_data.py      # from the repository root
```

| dataset | revision | license | used by |
|---|---|---|---|
| [`nebius/SWE-agent-trajectories`](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | `68195a14` | CC-BY-4.0 | every experiment in `trajectories/` |

Each trajectory is a recorded SWE-agent session on a real GitHub issue. Per the dataset card, the
issues come from Nebius's SWE-bench-extra collection (issues gathered from Python repositories
with the SWE-bench method) and the development split of SWE-bench, and the agent's actions were
chosen by Nebius's Llama-based models (`swe-agent-llama-8b`, `-70b`, `-405b`). Shard `00000` holds
the data of every reported experiment. Shard `00001` is used only for pilots.
