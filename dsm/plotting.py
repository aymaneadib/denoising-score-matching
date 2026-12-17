"""Plotting style and the figure of the notebook computed by the module. The figure is saved to figs/ as PNG (200 dpi)
and PDF, then shown.

    fig_b1   Sec. 4.2   plain Langevin against the basin prediction, and the barrier sweep
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats


# ---- Style ----------------------------------------------------------------------------------------------------------

FIGDIR = "figs"

# Okabe-Ito colour-blind-safe palette, used in every figure
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7",
          sky="#56B4E9", yellow="#B8A400", black="#222222", grey="#888888")


def use_style():
    """Matplotlib settings shared by every figure."""
    plt.rcParams.update({
        "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 10.5,
        "lines.linewidth": 2.2, "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    })


def savefig(fig, name):
    """Save a figure to figs/ as PNG (200 dpi) and PDF, then show it."""
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(f"{FIGDIR}/{name}.png", dpi=200)
    fig.savefig(f"{FIGDIR}/{name}.pdf")
    plt.show()


# ---- Sec. 4.2 ---------------------------------------------------------------------------------------------------

def fig_b1(P1, SW, settings, sweep_deltas, sweep_shifts):
    """Three frozen-limit panels (prediction curve and measurement against the shift m) and the descriptive barrier
    sweep (measured minus predicted weight against Delta, one line per shift)."""
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))

    for a_, s in zip(ax[:3], settings):
        R_ = [r for r in P1 if r["setting"] == s]
        shifts = np.linspace(-7, 7, 100)
        a_.plot(shifts, scipy.stats.norm.sf((R_[0]["xv"] - shifts) / R_[0]["smax"]), color=OI["black"], label="prediction")
        a_.errorbar([r["m"] for r in R_], [r["meas"] for r in R_], yerr=[r["se"] for r in R_],
                    color=OI["blue"], marker="o", capsize=3, ls="none", label="measured ($\\pm$1 SE)")
        a_.axhline(s[2], color=OI["grey"], ls=":", lw=1)                 # true weight pi_1
        worst = max(R_, key=lambda r: abs(r["z"]))
        a_.set_title(f"$d={s[0]},\\Delta={s[1]},\\pi_1={s[2]}$\n$\\sigma_{{max}}={R_[0]['smax']:.2f}$, separatrix $x_v={R_[0]['xv']:.3f}$", fontsize=11)
        a_.set_xlabel("shift $m$ of the start")
        a_.text(0.96, 0.04, f"largest deviation {max(abs(r['bias']) for r in R_):.3f}\nlargest $|z|$ = {abs(worst['z']):.1f}",
                transform=a_.transAxes, fontsize=10, ha="right", va="bottom")
    ax[0].set_ylabel("final heavy-mode weight"); ax[0].legend(fontsize=9, loc="upper left")

    a_ = ax[3]
    for m, col in zip(sweep_shifts, [OI["blue"], OI["orange"], OI["green"]]):
        pts = sorted([r for r in SW if r["m"] == m], key=lambda r: r["setting"][1])
        a_.errorbar([r["setting"][1] for r in pts], [r["bias"] for r in pts], yerr=[r["se"] for r in pts], color=col, marker="o", capsize=3,
                    label=f"shift $m={m}$")
    a_.axhline(0, color=OI["black"], lw=1)
    bar_of = {r["setting"][1]: r["barrier"] for r in SW}
    a_.set_xticks(sweep_deltas); a_.set_xticklabels([f"{dl}\n{bar_of[dl]:.1f} nats" for dl in sweep_deltas], fontsize=10)
    a_.set_xlabel("$\\Delta$ and barrier of the lighter mode"); a_.set_ylabel("measured $-$ predicted weight")
    a_.set_title("barrier sweep, $(d,\\pi_1)=(10,0.9)$\n(descriptive)", fontsize=11); a_.legend(fontsize=9)
    fig.tight_layout(); savefig(fig, "fig_B1_langevin_init")
