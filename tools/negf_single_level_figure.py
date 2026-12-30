#!/usr/bin/env python3
"""Plot the single-level example for the NEGF article in both languages."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "assets/img/posts/2026-07-22-negf-from-scratch"
INK, SEA, CLAY = "#253e57", "#146a72", "#a44830"


def plot(mobile):
    # x is the detuning in half-widths. Fixed total broadening, f_L=1 and f_R=0.
    x = np.linspace(-4, 4, 401)
    shape = 1 / (1 + x**2)
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2,
                             figsize=(4.3, 6.8) if mobile else (9.4, 3.65))
    fig.subplots_adjust(left=.14 if mobile else .065, right=.96, top=.92 if mobile else .85,
                        bottom=.105 if mobile else .20, wspace=.22, hspace=.58)
    for ax, title in zip(axes, ["Transmission  T(E)", r"Occupied spectrum  $G^n(E)/A_{\max}$"]):
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=11)
        ax.set(xlim=(-4, 4), ylim=(0, 1), xticks=[-4, -2, 0, 2, 4],
               yticks=[0, .25, .5, .75, 1], yticklabels=["0", ".25", ".50", ".75", "1"])
        ax.set_xlabel(r"$(E-\tilde{\epsilon}_d)\,/\,(\gamma/2)$", color=INK, labelpad=4)
        ax.tick_params(colors=INK, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe6ec", linewidth=.75)
        ax.axvline(0, color="#bccbd8", linewidth=.8, zorder=0)
    for fraction, label, color, style in [(.75, "3 : 1", SEA, "-"), (.25, "1 : 3", CLAY, "--")]:
        transmission = 4 * fraction * (1 - fraction) * shape
        assert np.isclose(transmission.max(), .75)
        axes[1].plot(x, fraction * shape, style, color=color, linewidth=2.5,
                     label=label)
    axes[0].plot(x, transmission, color=INK, linewidth=2.5)
    axes[0].text(0, .84, "0.75 in both cases", ha="center", color=INK, weight="bold")
    axes[1].legend(title=r"$\gamma_L:\gamma_R$", frameon=False, loc="upper right",
                   labelcolor=INK, handlelength=1.8, borderpad=.15)
    suffix = "-mobile" if mobile else ""
    svg = OUT / f"fig-single-level-contact-swap{suffix}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"svg.hashsalt": "single-level", "font.size": 12, "axes.titlesize": 13,
                         "font.family": "DejaVu Sans", "path.simplify": False})
    for stacked in (False, True):
        plot(stacked)
