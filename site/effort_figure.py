"""The effort figure for the project page: the paper's figure (paper/make_figures.py, fig_effort) with the models that
were evaluated after the paper added from site/effort_added.json. Same data definitions, colours and style; the
paper's own figure file is not touched.

    uv run python site/effort_figure.py        # writes site/assets/effort.svg (and a PNG preview next to it)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "paper" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
plt, INK, INK2 = mf.plt, mf.INK, mf.INK2
ASTRA62, ERGO = "#111111", "#7b61c9"  # the two added models; every line is also labelled by name


def main() -> None:
    from matplotlib.lines import Line2D
    summ = json.loads((ROOT / "paper" / "data" / "effort.json").read_text())["summary"]
    summ.update(json.loads((ROOT / "site" / "effort_added.json").read_text()))
    hero = {h["model"]: h for h in json.loads((ROOT / "paper" / "data" / "hero.json").read_text())}
    if "claude-opus-5-5|max-2x" in summ:
        summ["claude-opus-5-5|max"] = {**summ["claude-opus-5-5|max"], **summ["claude-opus-5-5|max-2x"]}
    series = [("gpt-6.2-astra", ASTRA62, "GPT-6.2 Astra"), ("gpt-6-astra", mf.ASTRA, "GPT-6 Astra"), ("claude-fable-5-2", mf.FABLE, "Fable 5.2"),
              ("claude-opus-5-5", mf.OPUS, "Opus 5.5"), ("claude-haiku-5-5", mf.HAIKU, "Haiku 5.5"), ("claude-sonnet-5-5", mf.SONNET, "Sonnet 5.5"),
              ("claude-sonnet-4-5-20250929-v1:0", mf.SONNET45, "Sonnet 4.5"), ("ergo-1.0", ERGO, "Ergo 1.0 (all settings)"),
              ("muse-glimmer-30b", mf.OPEN, "Muse Glimmer 30B"), ("gemma-4-31b", mf.OPEN, "Gemma 4 31B (thinking off → on)")]
    order = ["low", "medium", "default", "high", "xhigh", "max", "think32k", "thinking-on"]
    setting_labels = {
        "tok": {("claude-fable-5-2", "low"): ((0, -9), "center"), ("claude-fable-5-2", "medium"): ((6, -2), "left"),
                ("claude-fable-5-2", "default"): ((5, 5), "left"), ("gpt-6-astra", "max"): ((-5, 5), "right"),
                ("claude-opus-5-5", "high"): ((6, -4), "left"), ("claude-opus-5-5", "xhigh"): ((0, -9), "center"),
                ("gpt-6.2-astra", "low"): ((0, -9), "center")},
        "usd": {},
    }
    name_place = {"tok": {"muse-glimmer-30b": (-1, (7, 0), "left"), "gemma-4-31b": (0, (-2, -10), "left"),
                          "gpt-6.2-astra": (1, (-5, 8), "right"), "ergo-1.0": (-1, (7, 0), "left"), "gpt-6-astra": (0, (-7, -3), "right")},
                  "usd": {"claude-opus-5-5": (0, (-5, 8), "right")}}
    leader = dict(arrowstyle="-", color="#c9c8c3", lw=0.6, shrinkA=1, shrinkB=3)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), gridspec_kw={"height_ratios": [1, 1.15]})
    column = []
    for ax, key in zip(axes, ("tok", "usd")):
        xkey = "out_tokens" if key == "tok" else "usd"
        for m, color, name in series:
            if key == "usd" and m in ("muse-glimmer-30b", "gemma-4-31b"):
                continue
            pts = [(e, summ[f"{m}|{e}"]) for e in order if f"{m}|{e}" in summ and summ[f"{m}|{e}"].get(xkey)]
            xs, ys = [p[xkey] for _, p in pts], [p["cov_all"] for _, p in pts]
            ax.plot(xs, ys, color=color, lw=1.1, alpha=0.75, zorder=2)
            for (e, _), x, y in zip(pts, xs, ys):
                ax.scatter([x], [y], s=34, marker="o", facecolor="white" if e == "default" else color, edgecolor=color,
                           linewidth=1.3, zorder=3)
                if (m, e) in setting_labels[key]:
                    off, ha = setting_labels[key][(m, e)]
                    ax.annotate(e, (x, y), xytext=off, textcoords="offset points", fontsize=6.2, color=color, ha=ha,
                                va="bottom" if off[1] > 0 else "top")
            if key == "usd" and m in ("gpt-6.2-astra", "gpt-6-astra", "claude-opus-5-5", "claude-fable-5-2"):  # the top-right cluster
                column.append(((xs[-1], ys[-1]), name, color))
                continue
            if key == "usd":
                off, ha = {"claude-haiku-5-5": ((-7, 4), "right")}.get(m, ((7, 0), "left"))
                ax.annotate(name, (xs[-1], ys[-1]), xytext=off, textcoords="offset points", fontsize=6.8, color=INK, va="center", ha=ha)
                continue
            i, off, ha = name_place[key].get(m, (int(np.argmin(xs)), (-7, 0), "right"))
            far = abs(off[0]) > 20 or abs(off[1]) > 20
            ax.annotate(name, (xs[i], ys[i]), xytext=off, textcoords="offset points", fontsize=6.8, color=INK, ha=ha,
                        va="center" if off[1] == 0 else "bottom" if off[1] > 0 else "top", arrowprops=leader if far else None)
        ax.set_xscale("log")
        ax.set_ylim(0.1, 1.09) if key == "tok" else ax.set_ylim(0.34, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_ylabel("truth inside the AI's 95% range\n(honest ≈ 95%)", fontsize=7.2)
    q = hero["qwen3.8-27b"]
    axes[0].scatter([q["tok_default"]], [q["default"]], s=34, marker="o", facecolor="white", edgecolor=mf.OPEN, linewidth=1.3, zorder=3)
    axes[0].annotate("Qwen3.8 (thinks by default)", (q["tok_default"], q["default"]), xytext=(7, 0), textcoords="offset points",
                     fontsize=6.8, color=INK, va="center")
    axes[0].set_xlim(400, 6e5)
    axes[0].set_xticks([1e3, 1e4, 1e5]); axes[0].set_xticklabels(["1k", "10k", "100k"])  # noqa: E702
    axes[0].set_xlabel("(a) reasoning per episode: median output tokens (log scale)", fontsize=7.5)
    axes[1].set_xlim(0.003, 12)
    axes[1].set_xticks([0.01, 0.1, 1, 10]); axes[1].set_xticklabels(["$0.01", "$0.10", "$1", "$10"])  # noqa: E702
    axes[1].set_xlabel("(b) API cost per episode, US dollars (log scale; Bedrock US-regional list prices)", fontsize=7.5)
    axes[1].text(0.01, 0.04, "open-weight models are self-hosted and not shown;\nsettings in the same order as in (a)",
                 transform=axes[1].transAxes, fontsize=6.4, color=INK2, ha="left", va="bottom")
    column.sort(key=lambda c: -c[0][1])
    ys_lab, gap = [], 0.055
    for (_, y), _, _ in column:
        ys_lab.append(min(y, ys_lab[-1] - gap) if ys_lab else min(y, 1.03))
    for ((x, y), name, color), yl in zip(column, ys_lab):
        axes[1].annotate(name, (x, y), xytext=(1.02, yl), textcoords=("axes fraction", "data"), fontsize=6.8, color=INK,
                         va="center", ha="left", annotation_clip=False,
                         arrowprops=dict(arrowstyle="-", color=mf._tint(color, 0.45), lw=0.7, shrinkA=0, shrinkB=3))
    handles = [Line2D([], [], color=INK2, marker="o", lw=0, markersize=5, markerfacecolor="white", label="default setting"),
               Line2D([], [], color=INK2, marker="o", lw=0, markersize=5, label="other settings"),
               Line2D([], [], color=INK2, lw=1.1, label="one line per model,\nlow to high setting")]
    axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.6, frameon=False)
    fig.subplots_adjust(left=0.115, right=0.80, bottom=0.075, top=0.98, hspace=0.30)
    out = ROOT / "site" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out / "effort.svg")
    fig.savefig(ROOT / "results" / "dist" / "board2" / "effort_preview.png", dpi=200)
    plt.close(fig)
    print("wrote", out / "effort.svg")


if __name__ == "__main__":
    main()
