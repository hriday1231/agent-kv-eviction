"""Writes every table of the paper as a .tex file in analysis/tables/, from the stored results.
The paper's tables are copies of these files with shorter captions.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "tables"

TYPE_NAME = {
    "obs_file": "File views", "reasoning": "Agent reasoning", "task_instructions": "Task instructions",
    "obs_exec": "Command output", "obs_edit_error": "Edit rejections", "action": "Agent commands",
    "issue": "Issue text", "obs_status": "Status lines", "obs_search": "Search results",
    "template": "Chat markup",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def session_composition() -> None:
    s = json.loads((ROOT / "trajectories/sharing/results/summary.json").read_text())
    comp, rep = s["composition_of_private"], s["repeated_share_by_type"]
    rows = sorted(comp, key=lambda k: -comp[k][0])
    lines = [r"\begin{table}[t]",
             r"\caption{What the private part of an agent session holds: the share of its tokens "
             r"in each kind of content, and the share of those tokens in lines that repeat an "
             r"earlier line of the session. Tokens pooled over " + str(s["windows"]) +
             f" windows of {s['window_tokens']['min']:,} to {s['window_tokens']['max']:,} tokens; "
             r"the interval is 95\%, from a bootstrap over windows.}",
             r"\label{tab:composition}", r"\centering", r"\small",
             r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"Content & Share (\%) & Repeated (\%) \\", r"\midrule"]
    for k in rows:
        lines.append(f"{TYPE_NAME.get(k, k)} & {pct(comp[k][0])} & {pct(rep[k][0])} \\\\")
    total = s["repeated_share_of_private"]
    lines += [r"\midrule",
              f"All private tokens & 100.0 & {pct(total[0])} ({pct(total[1])}--{pct(total[2])}) \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "composition.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


POLICY = {"snapkv": "SnapKV", "h2o": "H2O", "tova": "TOVA", "knorm": "Knorm",
          "keydiff": "KeyDiff", "streaming_llm": "StreamingLLM", "kvzip": "KVzip"}
MODEL = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "qwen2.5-7b": "Qwen2.5-7B", "qwen2.5-14b": "Qwen2.5-14B",
         "llama3.1-8b": "Llama-3.1-8B"}


def next_action(summary: Path, model: str, budgets=(1024, 2048), name: str | None = None,
                out: str | None = None) -> None:
    """Valid calls and exact agreement per policy, published(b) against exempt(b)."""
    s = json.loads(summary.read_text())
    c = s["conditions"]
    out = out or f"next_action_{model}"
    head = " & ".join("\\multicolumn{2}{c}{$b = " + f"{b:,}".replace(",", "{,}") + "$}"
                      for b in budgets)
    lines = [r"\begin{table}[t]",
             r"\caption{Next action of " + (name or MODEL.get(model, model)) + r" after eviction, "
             r"as published and with the shared prefix kept, at equal memory per session. Each "
             r"cell gives the share of windows in which the reply is a call SWE-agent can run, and "
             r"in parentheses the share in which the command equals the full-cache command. With "
             r"the full cache, " + pct(s["full"]["sdpa"]["valid"]) + r"\% of replies are valid "
             r"calls.}",
             r"\label{tab:" + out.replace("_", "-").replace(".", "") + "}", r"\centering",
             r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{@{}l" + "rr" * len(budgets) + "@{}}", r"\toprule",
             r"& " + head + r" \\",
             "Policy & " + " & ".join(["published & exempt"] * len(budgets)) + r" \\",
             r"\midrule"]
    for p, name in POLICY.items():
        cells = []
        for b in budgets:
            for v in ("published", "exempt"):
                k = c.get(f"{p}|{v}|{b}")
                cells.append("--" if k is None else
                             f"{pct(k['valid'][0])} ({pct(k['exact'][0])})")
        if any(x != "--" for x in cells):
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    if s.get("primary"):
        def gain(d):
            return (f"\\multicolumn{{2}}{{c}}{{{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to "
                    f"{100 * d[2]:+.1f})}}" if d else r"\multicolumn{2}{c}{--}")
        valid = [s["primary"].get(str(b), {}).get("valid_diff") for b in budgets]
        exact = [s.get("averaged", {}).get(f"exempt-published|exact|{b}", {}).get("diff")
                 for b in budgets]
        lines += [r"\midrule", "Gain, valid & " + " & ".join(map(gain, valid)) + r" \\",
                  "Gain, exact & " + " & ".join(map(gain, exact)) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / f"{out}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


NA = ROOT / "trajectories/next_action"
NA_ROWS = [("Qwen2.5-1.5B", NA / "results/summary_qwen2.5-1.5b.json", (1024, 2048)),
           ("Qwen2.5-7B", NA / "results/summary_qwen2.5-7b.json", (1024, 2048)),
           ("Llama-3.1-8B", NA / "results/summary_llama3.1-8b.json", (1024, 2048)),
           ("Qwen2.5-1.5B 4k", NA / "results_early/summary_qwen2.5-1.5b.json", (512, 1024))]


def next_action_summary() -> None:
    """Mean change over the seven policies when the prefix is kept."""
    lines = [r"\begin{table}[t]",
             r"\caption{Change in the agent's next action when the policy keeps the shared prefix "
             r"at equal memory per session, in percentage points, averaged over the seven policies "
             r"in each window. The budget is an eighth or a quarter of the window, which is "
             r"$b = 1{,}024$ and 2,048 for 8,192-token windows and 512 and 1,024 for the windows "
             r"cut at 4,096 tokens (4k). Every 95\% interval lies above zero "
             r"(Appendix~C).}",
             r"\label{tab:next-action}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"& & Full & \multicolumn{2}{c}{Valid call} & \multicolumn{2}{c}{Same command} \\",
             r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Model & $n$ & cache & 1/8 & 1/4 & 1/8 & 1/4 \\", r"\midrule"]
    for name, f, budgets in NA_ROWS:
        s = json.loads(f.read_text())
        valid = [s["primary"][str(b)]["valid_diff"][0] for b in budgets]
        exact = [s["averaged"][f"exempt-published|exact|{b}"]["diff"][0] for b in budgets]
        n = s["primary"][str(budgets[0])]["windows"]
        lines.append(f"{name} & {n} & {pct(s['full']['sdpa']['valid'])} & "
                     + " & ".join(f"{100 * x:+.1f}" for x in valid + exact) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "next_action_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def next_action_detail() -> None:
    def cell(d):
        return f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]"
    lines = [r"\begin{table*}[t]",
             r"\caption{The agent's next action, every pre-registered comparison. Each cell is the "
             r"difference in percentage points, averaged over the seven policies in each window, "
             r"with its 95\% interval from 2,000 bootstrap resamples of windows. Budgets are an "
             r"eighth and a quarter of the window. First-use windows are those whose full-cache "
             r"command is a documented command not used earlier in the window.}",
             r"\label{tab:next-action-detail}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"& & & \multicolumn{2}{c}{Valid call} & \multicolumn{2}{c}{Same command} \\",
             r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Model & Comparison & $n$ & 1/8 & 1/4 & 1/8 & 1/4 \\", r"\midrule"]
    comps = [("exempt-published", "averaged", r"vs published$(b)$"),
             ("exempt-published", "averaged_first_use", r"\quad first-use windows"),
             ("exempt-published_plus_prefix", "averaged",
              r"vs published$(b{+}P)$")]
    for i, (name, f, budgets) in enumerate(NA_ROWS):
        s = json.loads(f.read_text())
        if i:
            lines.append(r"\addlinespace")
        for j, (comp, part, label) in enumerate(comps):
            cells = [s[part][f"{comp}|{k}|{b}"] for k in ("valid", "exact") for b in budgets]
            lines.append(f"{name if j == 0 else ''} & {label} & {cells[0]['windows']} & "
                         + " & ".join(cell(c["diff"]) for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "next_action_detail.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


EX = ROOT / "trajectories/exemption/results"
RECALL_POLICIES = ["streaming_llm", "h2o", "snapkv", "tova", "knorm", "keydiff"]


def recall_detail(model: str) -> None:
    s = json.loads((EX / f"summary_{model}.json").read_text())
    r, p, k = s["retention"], s["paired"], s["prefix_kept"]
    budgets = sorted({int(key.split("|")[2]) for key in r})

    def cell(d):
        return f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]"
    lines = [r"\begin{table*}[t]",
             r"\caption{Recall of " + MODEL[model] + r" after eviction, per policy and budget $b$. "
             r"Kept is the share of the shared prefix a published policy keeps. Signatures are "
             r"questions whose answer lies in the tool documentation, own facts those whose answer "
             r"lies in the session's own history. The last two columns are paired differences in "
             r"own-fact recall, in points, with 95\% intervals.}",
             r"\label{tab:recall-" + model.replace(".", "") + "}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"& & & \multicolumn{2}{c}{Signatures (\%)} & \multicolumn{2}{c}{Own facts (\%)} & "
             r"\multicolumn{2}{c}{Own facts, $\mathrm{exempt}(b)$ minus} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Policy & $b$ & Kept (\%) & published & exempt & published & exempt & "
             r"$\mathrm{published}(b)$ & $\mathrm{published}(b{+}P)$ \\", r"\midrule"]
    first = True
    for pol in RECALL_POLICIES:
        if f"{pol}|published|{budgets[0]}|prefix" not in r:
            continue
        if not first:
            lines.append(r"\addlinespace")
        first = False
        for i, b in enumerate(budgets):
            g = lambda v, t: pct(r[f"{pol}|{v}|{b}|{t}"]["retention"][0])
            lines.append(
                f"{POLICY[pol] if i == 0 else ''} & {b:,} & {pct(k[f'{pol}|published|{b}'])} & "
                f"{g('published', 'prefix')} & {g('exempt', 'prefix')} & "
                f"{g('published', 'private')} & {g('exempt', 'private')} & "
                f"{cell(p[f'{pol}|{b}|private|exempt-published']['diff'])} & "
                f"{cell(p[f'{pol}|{b}|private|exempt-published_plus_prefix']['diff'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / f"recall_{model}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def workdir() -> None:
    """StreamingLLM and the working-directory question, every model."""
    lines = [r"\begin{table}[t]",
             r"\caption{StreamingLLM, share of questions answered correctly as published and with "
             r"the shared prefix kept, for the working-directory question and for every other "
             r"own-fact question together.}",
             r"\label{tab:workdir}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Working directory} & \multicolumn{2}{c}{Other own facts} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Model & $b$ & published & exempt & published & exempt \\", r"\midrule"]
    for model in MODEL:
        counts = {}
        for f in sorted(EX.glob(f"{model}_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                for pr in rec["probes"]:
                    if pr["in_prefix"] or pr["excluded"] or not pr.get("eligible", True):
                        continue
                    c = {(x["policy"], x["variant"], x["budget"]): x for x in pr["conditions"]}
                    for b in (1024, 2048):
                        a = c.get(("streaming_llm", "published", b))
                        e = c.get(("streaming_llm", "exempt", b))
                        if a and e:
                            key = (b, pr["kind"] == "status_dir")
                            n, x, y = counts.get(key, (0, 0, 0))
                            counts[key] = (n + 1, x + a["ok"], y + e["ok"])
        for i, b in enumerate((1024, 2048)):
            wd, other = counts[(b, True)], counts[(b, False)]
            lines.append(f"{MODEL[model] if i == 0 else ''} & {b:,} & "
                         f"{pct(wd[1] / wd[0])} & {pct(wd[2] / wd[0])} & "
                         f"{pct(other[1] / other[0])} & {pct(other[2] / other[0])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "workdir.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def capacity_main(budget: int = 2048) -> None:
    """Sessions per GPU at one budget."""
    order = list(MODEL)
    files = sorted((ROOT / "serving/capacity/results").glob("*.json"), key=lambda f: (
        next((i for i, k in enumerate(order) if f.stem.startswith(k + "_")), len(order)), f.stem))
    lines = [r"\begin{table}[t]",
             r"\caption{Sessions per GPU at $b = 2{,}048$ entries per layer, from the KV-cache "
             r"capacity that vLLM allocates. With the prefix shared, a session costs the same "
             r"whether its policy keeps the prefix or not. Without sharing, keeping the prefix "
             r"costs $b+P$ entries per session. The full cache holds whole 8,192-token windows "
             r"with the prefix shared. Each session also holds its 384-token reply.}",
             r"\label{tab:capacity}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"& & Full & Prefix & No \\",
             r"Model & GPU & cache & shared & sharing \\", r"\midrule"]
    for f in files:
        r = json.loads(f.read_text())
        name = next((v for k, v in MODEL.items() if f.stem.startswith(k + "_")), r["model"])
        gpu = r["gpu"].replace("NVIDIA ", "").replace("-SXM4-80GB", " 80GB")
        s = r["sessions_per_gpu"]
        lines.append(f"{name} & {gpu} & {s['full_cache']['shared_prefix']:,} & "
                     f"{s[f'b={budget}']['exempt(b) or published(b), shared prefix']:,} & "
                     f"{s[f'b={budget}']['published(b+P), no sharing']:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "capacity_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def capacity(budgets=(1024, 2048)) -> None:
    order = list(MODEL)                       # rows in the order of MODEL, then by GPU name
    files = sorted((ROOT / "serving/capacity/results").glob("*.json"), key=lambda f: (
        next((i for i, k in enumerate(order) if f.stem.startswith(k + "_")), len(order)), f.stem))
    if not files:
        return
    head = " & ".join("$b = " + f"{b:,}".replace(",", "{,}") + "$" for b in budgets)
    lines = [r"\begin{table*}[t]",
             r"\caption{Sessions per GPU, from the KV-cache capacity vLLM allocates with prefix "
             r"caching on (90\% of GPU memory). With the shared prefix stored once, a session that "
             r"keeps $b$ entries per layer costs the same whether its policy keeps the prefix or "
             r"not. Without sharing, keeping the prefix costs $b+P$ entries per session. Each "
             r"session also holds the 384-token reply it generates.}",
             r"\label{tab:capacity-full}", r"\centering", r"\small",
             r"\begin{tabular}{@{}llr" + "r" * (1 + 2 * len(budgets)) + "@{}}", r"\toprule",
             r"Model & GPU & KV tokens & Full cache & \multicolumn{" + str(len(budgets)) +
             r"}{c}{Shared prefix} & \multicolumn{" + str(len(budgets)) + r"}{c}{No sharing} \\",
             r"& & & & " + head + " & " + head + r" \\", r"\midrule"]
    for f in files:
        r = json.loads(f.read_text())
        name = next((v for k, v in MODEL.items() if k in f.stem), r["model"])
        gpu = r["gpu"].replace("NVIDIA ", "")
        s = r["sessions_per_gpu"]
        shared = [f'{s[f"b={b}"]["exempt(b) or published(b), shared prefix"]:,}' for b in budgets]
        alone = [f'{s[f"b={b}"]["published(b+P), no sharing"]:,}' for b in budgets]
        lines.append(f"{name} & {gpu} & {r['kv_capacity_tokens']:,} & "
                     f"{s['full_cache']['shared_prefix']:,} & " + " & ".join(shared + alone) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "capacity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prefix_copies() -> None:
    """Share of the budget a published policy spends on copies of the prefix."""
    models = [("qwen2.5-1.5b", "1.5B"), ("qwen2.5-7b", "7B"), ("qwen2.5-14b", "14B"),
              ("llama3.1-8b", "Llama")]
    kept, P = {}, {}
    for m, _ in models:
        kept[m] = json.loads((EX / f"summary_{m}.json").read_text())["prefix_kept"]
        P[m] = 1152 if m.startswith("llama") else 1136
    lines = [r"\begin{table}[t]",
             r"\caption{Share of the budget that each published policy spends on copies of the "
             r"shared prefix, in percent: the share of the prefix it keeps times $P/b$.}",
             r"\label{tab:copies}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{2}{c}{" + s + "}" for _, s in models) + r" \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             "Policy" + " & 1/8 & 1/4" * len(models) + r" \\", r"\midrule"]
    for p in RECALL_POLICIES:
        cells = []
        for m, _ in models:
            for b in (1024, 2048):
                v = kept[m].get(f"{p}|published|{b}")
                cells.append("" if v is None else f"{100 * v * P[m] / b:.1f}")
        lines.append(POLICY[p] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "prefix_copies.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session_composition()
    prefix_copies()
    capacity()
    capacity_main()
    next_action_summary()
    next_action_detail()
    workdir()
    for model in MODEL:
        if (NA / f"results/summary_{model}.json").exists():
            next_action(NA / f"results/summary_{model}.json", model)
        if (EX / f"summary_{model}.json").exists():
            recall_detail(model)
    next_action(NA / "results_early/summary_qwen2.5-1.5b.json", "qwen2.5-1.5b", (512, 1024),
                name="Qwen2.5-1.5B on windows cut at 4,096 tokens", out="next_action_early")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
