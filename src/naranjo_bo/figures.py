"""Figures added in the revision. Online Resource Figure S9: best-of-k curve from the phase 1 grid sweep.

    python -m naranjo_bo.figures --revision results/revision --out results/figures
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, AXIS, GRID, SERIES = "#191919", "#666666", "#999999", "#e6e6e6", "#257de0"


def figure_s9(revision_dir, out):
    b = pd.read_csv(os.path.join(revision_dir, "grid_best_of_k.csv"))
    R = json.load(open(os.path.join(revision_dir, "results.json")))
    fig, ax = plt.subplots(figsize=(6.3, 3.6), dpi=300)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    y, sd = b.agreement_select_by_iwas * 100, b.sd * 100
    ax.fill_between(b.k, y - sd, y + sd, color=SERIES, alpha=0.15, lw=0)
    ax.plot(b.k, y, color=SERIES, lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
    refs = [(R["GRID_CV_GLOBAL_T_AGREE"], f"Cross-validated global T ({R['GRID_CV_GLOBAL_T_AGREE']:.1f}%)"),
            (R["GRID_MV_AGREE"], f"Majority vote ({R['GRID_MV_AGREE']:.1f}%)"),
            (R["GRID_BASE_AGREE"], f"Baseline prompt, T = 0 ({R['GRID_BASE_AGREE']:.1f}%)")]
    for v, lab in refs:
        ax.axhline(v, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(b.k.max() + 0.35, v, lab, va="center", ha="left", fontsize=7.5, color=INK)
    ax.text(1.25, y.iloc[0] - 0.9, f"{y.iloc[0]:.1f}%", fontsize=8, color=INK, ha="left", va="top")
    ax.text(b.k.max(), y.iloc[-1] + 1.0, f"{y.iloc[-1]:.1f}%", fontsize=8, color=INK, ha="center")
    ax.set_xlim(0.5, b.k.max() + 0.3)
    ax.set_ylim(56, 76)
    ax.set_xticks(range(1, int(b.k.max()) + 1))
    ax.set_yticks(range(56, 77, 4))
    ax.set_xlabel("Temperature runs available per case (k)", fontsize=9, color=INK)
    ax.set_ylabel("Causality category agreement (%)", fontsize=9, color=INK)
    fig.subplots_adjust(left=0.1, right=0.68, bottom=0.14, top=0.96)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "FigureS9_best_of_k.png"), dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--revision", default="results/revision")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    figure_s9(a.revision, a.out)


if __name__ == "__main__":
    main()
