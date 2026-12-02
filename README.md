# KV-cache eviction for LLM agents, with the shared prefix counted once

Code and results for the paper "Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect
on the Shared System Prompt" by Hriday Ampavatina and Magdalini Eirinaki. Every session of an LLM
agent starts with the same system prompt and tool documentation, and a serving engine with prefix
caching stores that shared prefix once for all sessions. We measure seven published KV-cache eviction policies on
recorded SWE-agent sessions with memory counted per session, and we compare each policy as
published with the same policy changed to keep the shared prefix.

The paper is on arXiv as [arXiv:2612.00909](https://arxiv.org/abs/2612.00909).

## Check the results (no GPU)

Every result in the paper is stored in this repository. These commands rebuild every table and
figure of the paper from the stored results in about a minute:

```bash
pip install -r requirements.txt       # Python 3.12
python analysis/make_tables.py        # writes analysis/tables/
python analysis/make_figures.py       # writes analysis/figures/
```

The folders `analysis/tables/` and `analysis/figures/` already hold the output, so you can compare
them with the paper without running anything. The tables read one summary file per experiment and
model, and the analysis scripts rebuild those summaries from the per-window results, also without a
GPU. The next-command analysis reads the trajectories too, so it needs the data download first:

```bash
python trajectories/exemption/analyze.py --model qwen2.5-7b      # recall, one model at a time
python trajectories/fetch_data.py                                # pinned data, checksum checked
python trajectories/next_action/analyze.py --model qwen2.5-7b    # next command
python trajectories/next_action/analyze.py --model qwen2.5-1.5b --results trajectories/next_action/results_early
```

The rebuilt tables and summaries are identical to the stored ones, and the figures differ only in
the date written into each PDF.

## Reproduce the runs (GPU)

```bash
python trajectories/fetch_data.py                                # pinned data, checksum checked
python trajectories/sharing/run.py                               # what a session holds, CPU only
python trajectories/exemption/run.py --model qwen2.5-1.5b        # recall after eviction
python trajectories/next_action/run.py --model qwen2.5-1.5b      # next command after eviction
python trajectories/next_action/run.py --model qwen2.5-1.5b --early   # windows cut at 4,096 tokens
```

The models are `qwen2.5-1.5b`, `qwen2.5-7b`, `qwen2.5-14b` and `llama3.1-8b`, each pinned to one
revision in `kvlab/model.py`. Llama is gated on Hugging Face, so it needs `HF_TOKEN` set. The 1.5B
model fits on a 16 GB GPU, the 7B and 8B models need 48 GB, and the 14B model needs 80 GB. To split
a run over n processes or machines, add `--part k/n`. Every run writes one line per window and
resumes where it stopped.

Sessions per GPU come from the KV-cache capacity that vLLM allocates. vLLM pins its own torch, so
it runs in a separate environment:

```bash
pip install -r serving/requirements-vllm.txt
python serving/capacity/run.py --model qwen2.5-7b --prefix 1136   # 1152 for llama3.1-8b
```

Each run writes a `.meta.json` file next to its results with the checksum of the data, the model
revision, the package versions and the SHA-256 of the experiment's `PREREGISTRATION.md`, which
was written before the run.

## Layout

| Folder | What it holds | In the paper |
|---|---|---|
| `trajectories/sharing/` | What an agent session holds: the shared prefix, the private part and its repeated lines | Appendix A |
| `trajectories/exemption/` | Recall after eviction, in the three variants of every policy | Results, Appendices B and D |
| `trajectories/next_action/` | The agent's next command after eviction, with the pilot in `pilot/` and windows cut at 4,096 tokens in `results_early/`, which the paper doesn't report | Results, Appendices B and E |
| `serving/capacity/` | Sessions per GPU from vLLM's KV-cache capacity | Results, Appendix C |
| `kvlab/` | Shared code: models, windows, recall questions, the valid-call rule and eviction | |
| `analysis/` | Every table and figure of the paper, built from the stored results | |
| `data/` | The data manifest. Downloads go to `data/raw/`, which is not committed | |

## Environment

The results were produced with Python 3.12 and the versions in `requirements.txt`, and
`requirements-lock.txt` holds the full environment. The Qwen2.5-1.5B recall runs used one RTX 5070
Ti, and the other runs used single rented NVIDIA A40, RTX A6000, L40S and A100 80GB GPUs. A
condition and its full-cache baseline always run in the same process on the same GPU, because
different GPUs can give slightly different numbers for the same input.

## License

The code is under the MIT License in `LICENSE`. The stored results, tables and figures are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The trajectories keep their own license
(CC-BY-4.0), listed in `data/README.md`, and the results include text from them.

## Citation

```bibtex
@misc{ampavatina2026evaluating,
  title         = {Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt},
  author        = {Ampavatina, Hriday and Eirinaki, Magdalini},
  year          = {2026},
  eprint        = {2612.00909},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.00909}
}
```
