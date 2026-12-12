"""Render only aggregate data from a CSV produced by matrix.py."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "summary.csv").open() as f:
        data = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6))
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.15, top=0.73, wspace=0.31)
    fig.text(
        0.03,
        0.913,
        "HumanEva-I   /   Nine paired pose experiments",
        size=21,
        weight="bold",
        color="#142c46",
    )
    fig.text(
        0.03,
        0.845,
        "S2   •   Walking 1   •   C1   •   300 frames      |      Both spatial treatments include mild bilateral denoising.",
        size=11,
        color="#45596a",
    )
    y = [8, 7, 6, 4.6, 3.6, 2.6, 1.2, 0.2, -0.8]
    colors = ["#51687e", "#087766", "#6849a3"] * 3
    for ax, (field, title, lim, fmt) in zip(
        axes,
        [
            ("delta_pck_pp", "PCK change (pp)", (-0.84, 0.29), "+.3f"),
            (
                "accel_error_px_frame2",
                "Acceleration error (px/frame²)",
                (0, 1.18),
                ".3f",
            ),
            ("compute_ms", "Compute (ms/frame)", (0, 64), ".2f"),
        ],
        strict=True,
    ):
        ax.set_title(
            title, fontsize=11, pad=10, fontweight="bold", loc="left", color="#142c46"
        )
        ax.set(xlim=lim, ylim=(-1.4, 8.6), yticks=[], xticks=[])
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#9cadbf", linewidth=0.8)
        for j, (r, yy) in enumerate(zip(data, y, strict=True)):
            v = float(r[field])
            ax.barh(yy, v, height=0.49, color=colors[j])
            ax.text(
                v + (0.02 if v >= 0 else -0.02) * (lim[1] - lim[0]),
                yy,
                format(v, fmt) if v else "ref.",
                va="center",
                ha="left" if v >= 0 else "right",
                size=9,
            )
            if ax is axes[0]:
                if j % 3 == 0:
                    ax.text(
                        -1.06,
                        yy,
                        ["Original", "CLAHE", "GLCAE"][j // 3],
                        transform=ax.get_yaxis_transform(),
                        weight="bold",
                        color="#142c46",
                        va="center",
                    )
                ax.text(
                    -0.60,
                    yy,
                    ["Raw", "Butterworth", "Savitzky–Golay"][j % 3],
                    transform=ax.get_yaxis_transform(),
                    color=colors[j],
                    va="center",
                )
        for yy in (5.3, 1.9):
            ax.axhline(yy, color="#ced6dc", lw=0.7)
    fig.text(
        0.03,
        0.052,
        "PCK reference = 3349/3600 (93.03%). Higher PCK is better. Lower error and compute are better. Offline CPU pilot on one clip.",
        size=10,
        color="#45596a",
    )
    fig.savefig(folder / "comparison.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
