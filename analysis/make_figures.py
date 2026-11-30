"""Draws every figure of the paper as a PDF in analysis/figures/, from the stored results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "figures"
BUDGETS = [512, 1024, 2048, 3072]
POLICY = {"snapkv": "SnapKV", "h2o": "H2O", "tova": "TOVA", "knorm": "Knorm",
          "keydiff": "KeyDiff", "streaming_llm": "StreamingLLM", "kvzip": "KVzip"}
COLOR = {"snapkv": "#2a78d6", "h2o": "#eb6834", "tova": "#1baf7a", "knorm": "#eda100",
         "keydiff": "#e87ba4", "streaming_llm": "#008300", "kvzip": "#6250d6"}
MARKER = {"snapkv": "o", "h2o": "s", "tova": "^", "knorm": "D", "keydiff": "v",
          "streaming_llm": "P", "kvzip": "X"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def axes_style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{b:,}" for b in BUDGETS])


def exemption_summary(model: str) -> dict:
    return json.loads((ROOT / f"trajectories/exemption/results/summary_{model}.json").read_text())


def prefix_kept(model: str = "qwen2.5-1.5b") -> None:
    s = exemption_summary(model)
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    for p in POLICY:
        ys = [s["prefix_kept"].get(f"{p}|published|{b}") for b in BUDGETS]
        if None in ys:
            continue
        ax.plot(BUDGETS, [100 * y for y in ys], color=COLOR[p], marker=MARKER[p], markersize=3.5,
                linewidth=1.4, label=POLICY[p])
    axes_style(ax)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Entries kept per layer (b)")
    ax.set_ylabel("Shared prefix kept (%)")
    ax.legend(ncol=2, frameon=False, loc="upper left", handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "prefix_kept.pdf")
    plt.close(fig)


MODELS = [("qwen2.5-1.5b", "Qwen2.5\n1.5B"), ("qwen2.5-7b", "Qwen2.5\n7B"),
          ("qwen2.5-14b", "Qwen2.5\n14B"), ("llama3.1-8b", "Llama-3.1\n8B")]
SCORED = ["streaming_llm", "h2o", "snapkv", "tova", "knorm", "keydiff"]


def recall_by_model(budget: int = 1024) -> None:
    """Signature and own-fact recall, every model, at an eighth of the window."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15))
    width = 0.8 / len(SCORED)
    for gi, (model, _) in enumerate(MODELS):
        s = exemption_summary(model)
        for pi, p in enumerate(SCORED):
            pub = s["retention"].get(f"{p}|published|{budget}|prefix")
            if pub is None:
                continue
            x = gi - 0.4 + width * (pi + 0.5)
            ex = s["retention"][f"{p}|exempt|{budget}|prefix"]
            y0, y1 = 100 * pub["retention"][0], 100 * ex["retention"][0]
            ax = axes[0]
            ax.plot([x, x], [y0, y1], color=COLOR[p], linewidth=0.9, alpha=0.6)
            ax.plot(x, y0, marker=MARKER[p], markersize=3.6, markerfacecolor="white",
                    markeredgecolor=COLOR[p], markeredgewidth=0.9, linestyle="none")
            ax.plot(x, y1, marker=MARKER[p], markersize=3.6, color=COLOR[p], linestyle="none",
                    label=POLICY[p] if gi == 0 else None)
            d = s["paired"][f"{p}|{budget}|private|exempt-published"]["diff"]
            ax = axes[1]
            ax.errorbar(x, 100 * d[0], yerr=[[100 * (d[0] - d[1])], [100 * (d[2] - d[0])]],
                        color=COLOR[p], marker=MARKER[p], markersize=3.6, linewidth=0.9,
                        capsize=1.2, elinewidth=0.8, linestyle="none")
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([m[1] for m in MODELS])
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylim(0, 104)
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_title("Recall of command signatures", loc="left")
    axes[1].axhline(0, color=INK2, linewidth=0.6)
    axes[1].set_ylabel("Points")
    axes[1].set_title("Gain in recall of the session's own facts", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([0], [0], marker="o", markersize=3.6, markerfacecolor="white",
                       markeredgecolor=INK2, markeredgewidth=0.9, linestyle="none"),
                Line2D([0], [0], marker="o", markersize=3.6, color=INK2, linestyle="none")]
    labels += ["unchanged", "prefix kept"]
    fig.legend(handles, labels, ncol=len(labels), frameon=False, loc="lower center",
               handlelength=1.2, columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, w_pad=1.4, rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "recall_by_model.pdf")
    plt.close(fig)


def prefix_kept_by_model(budget: int = 1024) -> None:
    """Share of the prefix each published policy keeps, every model, at an eighth of the window."""
    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    width = 0.8 / len(SCORED)
    for gi, (model, _) in enumerate(MODELS):
        s = exemption_summary(model)
        for pi, p in enumerate(SCORED):
            y = s["prefix_kept"].get(f"{p}|published|{budget}")
            if y is None:
                continue
            x = gi - 0.4 + width * (pi + 0.5)
            ax.plot([x, x], [0, 100 * y], color=COLOR[p], linewidth=0.9, alpha=0.6)
            ax.plot(x, 100 * y, marker=MARKER[p], markersize=3.6, color=COLOR[p],
                    linestyle="none", label=POLICY[p] if gi == 0 else None)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_xlim(-0.5, len(MODELS) - 0.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 60)
    ax.set_ylabel("Shared prefix kept (%)")
    ax.legend(ncol=3, frameon=False, loc="upper left", handlelength=1.0, columnspacing=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "prefix_kept_by_model.pdf")
    plt.close(fig)


def schematic() -> None:
    """Three sessions on one GPU with prefix caching, published policy against prefix kept."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    blue, gray = COLOR["snapkv"], "#c9c7bf"
    n, P, size, gap, x0 = 6, 4, 0.10, 0.022, 0.50
    step = size + gap
    width = x0 + n * step + 0.03
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 2.0))

    def box(ax, x, y, kind):
        style = {"own": dict(facecolor=blue, edgecolor=blue),
                 "kept": dict(facecolor="white", edgecolor=INK2, hatch="//////"),
                 "prefix": dict(facecolor=gray, edgecolor=INK2)}[kind]
        ax.add_patch(Rectangle((x, y), size, size, linewidth=0.5, **style))

    for ax, kept, title in ((axes[0], False, "(a) Published policy"),
                            (axes[1], True, "(b) Shared prefix kept")):
        ax.set_xlim(0, width)
        ax.set_ylim(0, 1.0)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=8)
        shared_x = x0 + (n - P) / 2 * step
        for i in range(P):
            box(ax, shared_x + i * step, 0.80, "prefix")
        ax.text(shared_x + P * step - gap, 0.955, "shared prefix, one copy", ha="right",
                va="center", fontsize=7, color=INK)
        for r in range(3):
            y = 0.55 - r * 0.22
            ax.text(0.0, y + size / 2, f"Session {r + 1}", ha="left", va="center", fontsize=7,
                    color=INK)
            for i in range(n):
                box(ax, x0 + i * step, y, "kept" if not kept and i < 2 else "own")
            if kept:
                ax.plot([x0 - 0.015, x0 - 0.035, x0 - 0.035], [y + size / 2, y + size / 2,
                        0.80 + size / 2], color=INK2, linewidth=0.6)
        if kept:
            ax.plot([x0 - 0.035, shared_x - 0.01], [0.80 + size / 2] * 2, color=INK2,
                    linewidth=0.6)
    handles = [Rectangle((0, 0), 1, 1, facecolor=blue, edgecolor=blue),
               Rectangle((0, 0), 1, 1, facecolor=gray, edgecolor=INK2),
               Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="//////"),
               Line2D([0], [0], color=INK2, linewidth=0.6)]
    fig.legend(handles, ["the session's own entry", "shared prefix entry",
                         "prefix entry in the budget", "reads the shared prefix"],
               ncol=2, frameon=False, loc="lower center", fontsize=7, handlelength=1.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    fig.savefig(OUT / "schematic.pdf")
    plt.close(fig)


def variants() -> None:
    """The three variants on one toy window. Coordinates are inches, so the cells are square."""
    from matplotlib.patches import Rectangle
    blue, gray = COLOR["snapkv"], "#c9c7bf"
    P, H, size, step, x0 = 4, 12, 0.085, 0.1, 0.98
    W, DY = 3.45, 0.3  # room below the rows for the legend
    Ht = 1.55 + DY
    rows = [  # label, kept prefix cells, prefix kind, kept history cells, stored (shared, not shared)
        (r"published($b$)", {0, 2}, "copy", {7, 10, 14, 15}, ("6", "6")),
        (r"exempt($b$)", {0, 1, 2, 3}, "shared", {6, 7, 10, 12, 14, 15}, ("6", "10")),
        (r"published($b{+}P$)", {0, 1, 3}, "copy", {5, 7, 9, 10, 12, 14, 15}, ("10", "10")),
    ]
    fig = plt.figure(figsize=(W, Ht))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Ht)
    ax.axis("off")
    px1 = x0 + P * step - (step - size)
    hx0, hx1 = x0 + P * step, x0 + (P + H) * step - (step - size)
    for a, b, label in ((x0, px1, "prefix"), (hx0, hx1, "the session's own history")):
        ax.plot([a, b], [1.0 + DY, 1.0 + DY], color=INK2, linewidth=0.6)
        ax.text((a + b) / 2, 1.05 + DY, label, ha="center", va="bottom", fontsize=7, color=INK)
    cx1, cx2 = 2.82, 3.22
    ax.text((cx1 + cx2) / 2, 1.24 + DY, "entries stored\nper session", ha="center", va="bottom",
            fontsize=7, color=INK)
    ax.text(cx1, 1.0 + DY, "prefix\nshared", ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(cx2, 1.0 + DY, "not\nshared", ha="center", va="bottom", fontsize=7, color=INK)
    for r, (label, pk, kind, hk, stored) in enumerate(rows):
        y = 0.72 + DY - r * 0.28
        ax.text(x0 - 0.06, y + size / 2, label, ha="right", va="center", fontsize=7.5, color=INK)
        for i in range(P + H):
            if i < P and i in pk:
                style = (dict(facecolor=gray, edgecolor=INK2) if kind == "shared" else
                         dict(facecolor="white", edgecolor=INK2, hatch="//////"))
            elif i >= P and i in hk:
                style = dict(facecolor=blue, edgecolor=blue)
            else:
                style = dict(facecolor="white", edgecolor=GRID)
            ax.add_patch(Rectangle((x0 + i * step, y), size, size, linewidth=0.5, **style))
        for cx, v in zip((cx1, cx2), stored):
            ax.text(cx, y + size / 2, v, ha="center", va="center", fontsize=7.5, color=INK)
    handles = [Rectangle((0, 0), 1, 1, facecolor=blue, edgecolor=blue),
               Rectangle((0, 0), 1, 1, facecolor=gray, edgecolor=INK2),
               Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="//////"),
               Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRID)]
    fig.legend(handles, ["the session's own entry", "shared prefix entry",
                         "prefix entry in the budget", "discarded entry"],
               ncol=2, frameon=False, loc="lower center", fontsize=7, handlelength=1.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT / "variants.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    schematic()
    variants()
    prefix_kept()
    prefix_kept_by_model()
    recall_by_model()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
