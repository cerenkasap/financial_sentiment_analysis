"""Figures for the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finsent.data import LABELS

INK, MUTED, BLUE, GREY = "#1f2933", "#66727f", "#2563a8", "#b8c1cb"


def _bare(ax):
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, colors=INK)


def audit_chart(steps: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(steps))[::-1]
    values = [s["accuracy"] for s in steps]
    ax.barh(y, values, height=0.55, color=[GREY] + [BLUE] * (len(steps) - 1))
    for yi, step in zip(y, steps, strict=True):
        ax.text(step["accuracy"] + 0.01, yi, f"{step['accuracy']:.0%}", va="center", color=INK)
        baseline = step["majority_accuracy"]
        # SMOTE made the 2022 test set balanced, so guessing one class scores a third there.
        baseline = 1 / 3 if step is steps[0] else baseline
        ax.plot([baseline] * 2, [yi - 0.36, yi + 0.36], color=INK, lw=2)
    ax.set_yticks(y, [s["step"] for s in steps])
    ax.set_xticks([])
    ax.set_xlim(0, 0.8)
    ax.set_title("What the 2022 accuracy becomes as each problem is fixed", loc="left", color=INK)
    fig.text(
        0.99, 0.01, "Black line: always guessing the largest class", ha="right", color=MUTED, size=9
    )
    _bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confusion_chart(matrix: list[list[int]], path: Path) -> None:
    counts = np.array(matrix)
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{share[i, j]:.0%}\n({counts[i, j]})",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.5 else INK,
            )
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Held-out test sentences", loc="left", color=INK)
    _bare(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_all(metrics: dict, folder: Path) -> None:
    audit_chart(metrics["audit_of_2022_result"], folder / "audit.png")
    confusion_chart(metrics["test"]["confusion_matrix"], folder / "confusion_matrix.png")
