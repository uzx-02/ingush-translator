"""Generate the benchmark progression figure for README.md.

Requires: matplotlib, numpy, scipy
Usage:
    python scripts/plot_benchmarks.py
    python scripts/plot_benchmarks.py --show
"""

import argparse
import os

import matplotlib
import numpy as np
from scipy.interpolate import PchipInterpolator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark progression chart.")
    parser.add_argument(
        "--output",
        default="docs/assets/benchmark_progression.png",
        help="Output image path (default: docs/assets/benchmark_progression.png)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================
    BG = "#F8FAFC"
    NAVY = "#172554"
    MUTED = "#64748B"
    GRID = "#E2E8F0"
    BLUE = "#3B82F6"
    TEAL = "#0F9D83"
    GREY = "#94A3B8"
    PURPLE = "#818CF8"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    })

    # ============================================================
    # 2. DATA
    # ============================================================
    versions = ["v0", "v1", "v2"]
    avg_scores = [19.47, 25.75, 28.40]
    deltas = ["Baseline", "+6.28", "+8.93"]

    directions = ["inh → ru", "ru → inh"]
    chrf_vals = [28.66, 28.14]
    bleu_vals = [6.96, 4.58]

    # ============================================================
    # 3. FIGURE LAYOUT
    # ============================================================
    fig = plt.figure(figsize=(14, 8), facecolor=BG)

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[0.23, 1],
        width_ratios=[1.4, 1],
        hspace=0.16,
        wspace=0.24,
    )

    header = fig.add_subplot(gs[0, :])
    header.axis("off")

    header.text(
        0.0, 0.72,
        "MODEL BENCHMARKS",
        fontsize=10,
        fontweight="bold",
        color=TEAL,
        transform=header.transAxes,
    )
    header.text(
        0.0, 0.18,
        "Translation performance across model iterations",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
        transform=header.transAxes,
    )
    header.text(
        1.0, 0.55,
        "500 SENTENCES  |  UNSEEN HOLDOUT",
        fontsize=9,
        fontweight="bold",
        color=MUTED,
        ha="right",
        transform=header.transAxes,
    )

    # ============================================================
    # 4. PANEL ONE: MODEL PROGRESSION
    # ============================================================
    ax1 = fig.add_subplot(gs[1, 0])

    x = np.arange(len(versions))
    bar_colors = [GREY, BLUE, TEAL]

    bars = ax1.bar(
        x, avg_scores,
        width=0.48,
        color=bar_colors,
        edgecolor="none",
        zorder=3,
    )

    smooth_x = np.linspace(x.min(), x.max(), 200)
    smooth_y = PchipInterpolator(x, avg_scores)(smooth_x)

    ax1.plot(
        smooth_x, smooth_y,
        color=NAVY,
        linewidth=2.2,
        alpha=0.8,
        zorder=4,
    )
    ax1.scatter(
        x, avg_scores,
        s=65,
        color="white",
        edgecolors=NAVY,
        linewidths=2,
        zorder=5,
    )

    for i, (bar, score, delta) in enumerate(zip(bars, avg_scores, deltas)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            score + 1.5,
            f"{score:.2f}",
            ha="center",
            fontsize=12,
            fontweight="bold",
            color=NAVY,
        )
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            score - 3.2,
            delta,
            ha="center",
            fontsize=9,
            fontweight="medium",
            color="white" if i > 0 else NAVY,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["v0  ·  Zero-Shot", "v1  ·  Human LoRA", "v2  ·  Wiki BT"],
        fontsize=9,
        fontweight="medium",
    )
    ax1.set_ylim(0, 35)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylabel("ChrF++ Score", fontsize=10, fontweight="bold", labelpad=12)
    ax1.set_title(
        "01  |  Overall progression",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=20,
        color=NAVY,
    )
    ax1.yaxis.set_major_locator(MultipleLocator(5))
    ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax1.set_axisbelow(True)

    for spine in ax1.spines.values():
        spine.set_visible(False)

    ax1.tick_params(axis="both", length=0, pad=10)

    # ============================================================
    # 5. PANEL TWO: DIRECTIONAL COMPARISON
    # ============================================================
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_title(
        "02  |  Directional breakdown",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=20,
        color=NAVY,
    )

    y = np.arange(len(directions))
    height = 0.27

    b1 = ax2.barh(
        y - height / 1.7,
        chrf_vals,
        height=height,
        color=TEAL,
        label="ChrF++",
        zorder=3,
    )
    b2 = ax2.barh(
        y + height / 1.7,
        bleu_vals,
        height=height,
        color=PURPLE,
        label="BLEU",
        zorder=3,
    )

    for bars_group in [b1, b2]:
        for bar in bars_group:
            value = bar.get_width()
            ax2.text(
                value + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}",
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
                color=NAVY,
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels(directions, fontsize=10, fontweight="bold")
    ax2.set_xlim(0, 35)
    ax2.invert_yaxis()
    ax2.set_xlabel("Metric score", fontsize=9, fontweight="medium", labelpad=12)
    ax2.xaxis.set_major_locator(MultipleLocator(5))
    ax2.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    ax2.set_axisbelow(True)

    for spine in ax2.spines.values():
        spine.set_visible(False)

    ax2.tick_params(axis="both", length=0, pad=10)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        frameon=False,
        fontsize=9,
        ncol=2,
        handlelength=1.8,
        columnspacing=2.5,
    )

    # ============================================================
    # 6. FOOTER & EXPORT
    # ============================================================
    fig.text(0.075, 0.045, "BENCHMARK SUMMARY", fontsize=8, fontweight="bold", color=TEAL)
    fig.text(
        0.075, 0.018,
        "v2 achieves the highest overall holdout ChrF++ score: 28.40",
        fontsize=9,
        color=MUTED,
    )

    plt.subplots_adjust(left=0.075, right=0.95, top=0.94, bottom=0.17)

    fig.savefig(
        args.output,
        dpi=350,
        bbox_inches="tight",
        pad_inches=0.3,
        facecolor=BG,
    )

    if args.show:
        plt.show()

    plt.close(fig)
    print(f"Saved benchmark chart to {args.output}")


if __name__ == "__main__":
    main()
