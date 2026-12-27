"""Redraw the README graph from public aggregate counts. No chat files needed."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "results" / "spelling.csv").open(encoding="utf-8") as stream:
        data = {(r["variant"], r["version"]): r for r in csv.DictReader(stream)
                if r["model"] == "Dual normalization" and r["split"] == "external_development"}
    labels = {"original": "Original", "repeat": "Repeated vowels", "punct": "Added dots",
              "leet": "Digit substitutions", "mixed": "Digits + missing vowel"}
    bg, ink, muted, mint, violet = "#101529", "#f3f4ff", "#c0c7e1", "#66f4cb", "#a79af6"
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=bg)
    fig.subplots_adjust(left=.275, right=.895, top=.75, bottom=.17)
    ax.set_facecolor(bg)
    fig.text(.045, .885, "How much toxic chat did the scanner catch?", color=ink,
             weight="bold", size=19)
    fig.text(.045, .811, "Toxic recall   /   Dual normalization   /   External development data",
             color=muted, size=12)
    for offset, version, color, label in ((-.16, "previous", violet, "Previous"),
                                          (.16, "recovery", mint, "Spelling recovery")):
        values = [float(data[key, version]["recall"]) for key in labels]
        bars = ax.barh([i + offset for i in range(len(labels))], values,
                       height=.245, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=6, color=color,
                     fontsize=10, weight="bold")
    ax.set_yticks(range(len(labels)), labels.values(), color=ink, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="x", colors=muted, length=0, pad=8)
    ax.tick_params(axis="y", length=0, pad=14)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#30374f")
    ax.legend(loc="lower left", bbox_to_anchor=(-.39, -.29), ncol=2, frameon=False,
              labelcolor=ink, fontsize=11)
    fig.text(.95, .038, "Edited rows use simulated spellings.", ha="right", color=muted, size=10)
    fig.savefig(ROOT / "assets" / "spelling.png", dpi=145, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    main()
