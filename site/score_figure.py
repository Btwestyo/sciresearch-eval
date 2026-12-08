"""Score against effort, for the project page: the leaderboard score of every model and reasoning setting against (a)
output tokens, (b) API cost and (c) time per episode. Data: site/score_figure_data.json (the leaderboard rows plus the
median episode time on the same 66 tasks). Colours and style follow the paper's figures.

    uv run python site/score_figure.py        # writes site/assets/score.svg
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "paper" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
plt, INK, INK2 = mf.plt, mf.INK, mf.INK2
SERIES = [("gpt-6.2-astra", "#111111", "GPT-6.2 Astra"), ("gpt-6-astra", mf.ASTRA, "GPT-6 Astra"), ("claude-fable-5-2", mf.FABLE, "Fable 5.2"),
          ("claude-opus-5-5", mf.OPUS, "Opus 5.5"), ("claude-sonnet-5-5", mf.SONNET, "Sonnet 5.5"), ("claude-haiku-5-5", mf.HAIKU, "Haiku 5.5"),
          ("ergo-1.0", "#7b61c9", "Ergo 1.0"), ("claude-sonnet-4-5-20250929-v1:0", mf.SONNET45, "Sonnet 4.5"),
          ("qwen3.8-27b", mf.OPEN, "Qwen3.8-27B"), ("muse-glimmer-30b", mf.OPEN, "Muse Glimmer 30B"), ("gemma-4-31b", mf.OPEN, "Gemma 4 31B")]
ORDER = ["low", "medium", "default", "high", "xhigh", "max", "think32k", "thinking-on"]
PANELS = [("tokens", "(a) reasoning per episode: median output tokens", (400, 2.5e5), [1e3, 1e4, 1e5], ["1k", "10k", "100k"]),
          ("usd", "(b) API cost per episode, US dollars (Bedrock US-regional list prices; self-hosted models not shown)",
           (0.004, 9), [0.01, 0.1, 1], ["$0.01", "$0.10", "$1"]),
          ("minutes", "(c) time per episode, minutes: median wall-clock time, which includes the simulations and depends on load and hardware",
           (0.4, 110), [1, 10, 100], ["1", "10", "100"])]


def main() -> None:
    from matplotlib.lines import Line2D
    data = json.loads((ROOT / "site" / "score_figure_data.json").read_text())
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 9.2))
    for ax, (key, xlabel, xlim, ticks, ticklabels) in zip(axes, PANELS):
        ends = []
        for m, color, name in SERIES:
            pts = [(e, data[f"{m}|{e}"]) for e in ORDER if f"{m}|{e}" in data and data[f"{m}|{e}"].get(key)]
            if not pts:
                continue
            xs, ys = [p[key] for _, p in pts], [p["score"] for _, p in pts]
            ax.plot(xs, ys, color=color, lw=1.1, alpha=0.75, zorder=2)
            for (e, _), x, y in zip(pts, xs, ys):
                ax.scatter([x], [y], s=30, marker="o", facecolor="white" if e == "default" else color, edgecolor=color, linewidth=1.3, zorder=3)
            best = min(range(len(ys)), key=lambda i: ys[i])  # label each model at its best setting
            ends.append((xs[best], ys[best], name, color))
        ax.set_xscale("log"); ax.set_yscale("log")  # noqa: E702
        ax.set_xlim(*xlim); ax.set_ylim(3.2, 0.0028)  # noqa: E702 - inverted: better (lower) scores at the top
        ax.set_xticks(ticks); ax.set_xticklabels(ticklabels)  # noqa: E702
        ax.set_yticks([1, 0.1, 0.01]); ax.set_yticklabels(["1", "0.1", "0.01"])  # noqa: E702
        ax.set_xlabel(xlabel, fontsize=7.3)
        ax.set_ylabel("score on tasks with a wrong simulator\n(lower is better; better is up)", fontsize=7.2)
        # one label per model in a column at the right, in the order of the points they name, with a thin leader
        ends.sort(key=lambda t: t[1])
        n = len(ends)
        for i, (x, y, name, color) in enumerate(ends):
            ax.annotate(name, (x, y), xytext=(1.02, 0.97 - i * 0.94 / max(n - 1, 1)), textcoords="axes fraction", fontsize=6.8, color=INK,
                        va="center", ha="left", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=mf._tint(color, 0.45), lw=0.6, shrinkA=0, shrinkB=3))
    handles = [Line2D([], [], color=INK2, marker="o", lw=0, markersize=5, markerfacecolor="white", label="default setting"),
               Line2D([], [], color=INK2, marker="o", lw=0, markersize=5, label="other settings"),
               Line2D([], [], color=INK2, lw=1.1, label="one line per model, low to high setting")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.46, 0.995))
    fig.subplots_adjust(left=0.115, right=0.79, bottom=0.05, top=0.965, hspace=0.28)
    out = ROOT / "site" / "assets"
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out / "score.svg")
    preview = ROOT / "results" / "dist" / "board2"
    if preview.exists():
        fig.savefig(preview / "score_preview.png", dpi=170)
    plt.close(fig)
    print("wrote", out / "score.svg")


if __name__ == "__main__":
    main()
