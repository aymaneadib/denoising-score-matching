"""Plotting style and every figure of the notebook. Each figure is saved to figs/ as PNG (200 dpi) and PDF, then shown.

    fig_toy_langevin           Sec. 3.2   exact, plain Langevin and annealed Langevin clouds
    fig_b1                     Sec. 4.3   plain Langevin against the P1 curve, and the barrier sweep
    fig_b2                     Sec. 4.4   signed bias and fraction removed against sigma_top / sigma_c, VP panel
    fig_b2b                    Sec. 4.5   reduction to one dimension and the paper's sigma_max rule
    fig_predicted_vs_measured  Sec. 4.5   every prediction against its measurement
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


# ---- Sec. 3.2 -------------------------------------------------------------------------------------------------------

def fig_toy_langevin(x_true, x_plain, x_ald):
    """Three 2-d clouds side by side: exact samples, plain Langevin, annealed Langevin."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for a_, X, title in zip(ax, [x_true, x_plain, x_ald], ["exact samples", "plain Langevin", "annealed Langevin"]):
        a_.scatter(X[:, 0], X[:, 1], s=4, color=OI["blue"], alpha=0.6)
        a_.set_title(title); a_.set_xlabel("$x_1$"); a_.set_aspect("equal")
    ax[0].set_ylabel("$x_2$")
    fig.tight_layout(); savefig(fig, "fig_toy_langevin")


# ---- Sec. 4.3: B1 ---------------------------------------------------------------------------------------------------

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


# ---- Sec. 4.4: B2 ---------------------------------------------------------------------------------------------------

def fig_b2(B2, B2_VP, settings, kappa_max):
    """Top row: signed bias against sigma_top / sigma_c for each setting (predictions, both samplers, both controls),
    and the VP panel. Bottom row: fraction of the frozen bias removed by the SDE, against 1 - R."""
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.4))
    for k, s in enumerate(settings):
        R_ = [r for r in B2 if r["setting"] == s]
        x_ = [r["ratio"] for r in R_]
        a_ = ax[0, k]
        a_.fill_between(x_, [-r["tv"] for r in R_], [r["tv"] for r in R_], color=OI["grey"], alpha=0.12, label="$\\pm$ TV bound")
        a_.plot(x_, [r["b_fr"] for r in R_], color=OI["black"], ls="--", label="frozen bias (ODE prediction)")
        a_.plot(x_, [r["b_sde"] for r in R_], color=OI["red"], label="Eq. (4.1) (SDE prediction)")
        a_.errorbar(x_, [r["ode"]["b"] for r in R_], yerr=[r["ode"]["se"] for r in R_], color=OI["orange"], marker="s", capsize=3, label="Heun (ODE)")
        a_.errorbar(x_, [r["sde"]["b"] for r in R_], yerr=[r["sde"]["se"] for r in R_], color=OI["blue"], marker="o", capsize=3, label="ancestral (SDE)")
        a_.plot(x_, [r["ode0"]["b"] for r in R_], color=OI["green"], marker="s", mfc="none", ls=":", lw=1.2, label="Heun, exact prior (control)")
        a_.plot(x_, [r["sde0"]["b"] for r in R_], color=OI["sky"], marker="o", mfc="none", ls=":", lw=1.2, label="ancestral, exact prior (control)")
        a_.axvline(1.0, color=OI["green"], lw=1); a_.axhline(0, color=OI["black"], lw=0.6)
        a_.set_xscale("log"); a_.set_xlabel("$\\sigma_{top}/\\sigma_c$")
        a_.set_title(f"$(\\Delta,\\pi_1)={s}$, $\\sigma_c={R_[0]['sc']:.2f}$", fontsize=12)

        b_ = ax[1, k]
        if R_[0]["has_kappa"]:
            b_.errorbar(x_, [r["kappa"] for r in R_], yerr=[r["kappa_se"] for r in R_], color=OI["blue"], marker="o", capsize=3, label="ancestral (SDE)")
            b_.plot(x_, [1 - r["R"] for r in R_], color=OI["red"], label="Eq. (4.1): $1-R$")
            b_.axhline(kappa_max, color=OI["black"], ls=":", lw=1, label="$\\kappa_{max}$ (P3d, below $\\sigma_c/2$)")
            b_.axvline(1.0, color=OI["green"], lw=1); b_.axvline(0.5, color=OI["grey"], lw=0.8)
            b_.set_xscale("log"); b_.set_ylim(-0.3, 1.1); b_.set_xlabel("$\\sigma_{top}/\\sigma_c$")
            if k == 0:
                b_.set_ylabel("fraction of the frozen bias removed $\\kappa$"); b_.legend(fontsize=8, loc="upper left")
        else:
            b_.axis("off"); b_.text(0.5, 0.5, "$\\pi_1=1/2$: frozen bias is 0\n(symmetry control)", ha="center", va="center", transform=b_.transAxes)
    ax[0, 0].set_ylabel("signed bias of the heavy weight"); ax[0, 0].legend(fontsize=7.5, loc="lower right")

    a_ = ax[0, 3]                                                        # VP: one group per setting
    labels = {"ode": "Heun", "sde": "ancestral", "ode0": "Heun, exact prior", "sde0": "ancestral, exact prior"}
    for k, r in enumerate(B2_VP):
        for j, (key, col, mk) in enumerate([("ode", OI["orange"], "s"), ("sde", OI["blue"], "o"), ("ode0", OI["green"], "s"), ("sde0", OI["sky"], "o")]):
            a_.errorbar(k + 0.15 * (j - 1.5), r[key]["b"], yerr=r[key]["se"], color=col, marker=mk, mfc=col if "0" not in key else "none", capsize=3,
                        label=labels[key] if k == 0 else None)
        a_.plot([k], [r["b_fr"]], "D", color=OI["black"], label="frozen bias" if k == 0 else None)
    a_.axhline(0, color=OI["black"], lw=0.6); a_.set_xticks(range(len(B2_VP)))
    a_.set_xticklabels([f"$(\\Delta,\\pi_1)={r['setting']}$" for r in B2_VP], fontsize=9)
    a_.set_title("VP schedule (prior $\\mathcal{N}(0,I)$)", fontsize=12); a_.legend(fontsize=7.5)
    ax[1, 3].axis("off")
    fig.tight_layout(); savefig(fig, "fig_B2_top_level")


# ---- Sec. 4.5: B2b --------------------------------------------------------------------------------------------------

def fig_b2b(RED, B2, settings, hold):
    """Left: Heun bias minus the frozen prediction against d. Right: SDE bias over Eq. (4.1) against d (where R < 1).
    Filled markers: first setting, open markers: second; d = 1 grid points are the B2 sweep itself."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    series = [("grid", 0.5, OI["blue"], "o", "$\\sigma_{top}=0.5\\sigma_c$"), ("grid", 2, OI["orange"], "s", "$2\\sigma_c$"),
              ("grid", 8, OI["green"], "^", "$8\\sigma_c$"), ("rule", None, OI["red"], "D", "paper's $\\sigma_{\\max}$ rule")]
    for j, s in enumerate(settings):
        for (kind, ratio, col, mk, lab) in series:
            pts = sorted([r for r in RED if r["setting"] == s and r["kind"] == kind and (ratio is None or r["ratio"] == ratio)], key=lambda r: r["d"])
            if kind == "grid":                                             # d = 1: the sweep itself
                q = next(q for q in B2 if q["setting"] == s and q["ratio"] == ratio)
                pts = [dict(d=1, ode=q["ode"], sde=q["sde"], b_fr=q["b_fr"], b_sde=q["b_sde"], has_ratio=q["has_ratio"],
                            ratio_sde=q["ratio_sde"], ratio_se=q["ratio_se"])] + pts
            xs = np.array([r["d"] for r in pts]) * (1 + 0.04 * (2 * j - 1))
            ax[0].errorbar(xs, [r["ode"]["b"] - r["b_fr"] for r in pts], yerr=[r["ode"]["se"] for r in pts], color=col, marker=mk, capsize=2,
                           mfc=col if j == 0 else "none", ls="none", label=(lab if j == 0 else None))
            pr = [r for r in pts if r["has_ratio"]]
            ax[1].errorbar(np.array([r["d"] for r in pr]) * (1 + 0.04 * (2 * j - 1)), [r["ratio_sde"] for r in pr], yerr=[r["ratio_se"] for r in pr],
                           color=col, marker=mk, capsize=2, mfc=col if j == 0 else "none", ls="none")
    ax[0].axhline(0, color=OI["black"], lw=1); ax[0].set_xscale("log"); ax[0].set_xlabel("dimension $d$"); ax[0].set_ylabel("Heun bias $-$ frozen bias")
    ax[0].set_title("ODE (filled: $(12,0.9)$, open: $(8,0.7)$)", fontsize=12); ax[0].legend(fontsize=8.5)
    ax[1].axhline(1, color=OI["black"], lw=1); ax[1].axhspan(*hold, color=OI["grey"], alpha=0.12)
    ax[1].set_xscale("log"); ax[1].set_xlabel("dimension $d$"); ax[1].set_ylabel("SDE bias / Eq. (4.1)")
    ax[1].set_title("SDE, levels with $R<1$ (band: factor 2)", fontsize=12)
    fig.tight_layout(); savefig(fig, "fig_B2b_reduction")


# ---- Summary figure -------------------------------------------------------------------------------------------------

def fig_predicted_vs_measured(P1, P1_SW, B2, B2_VP, RED, RED_VP):
    """Left: measured against predicted heavy-mode weight (P1, P2, P4). Right: measured SDE bias against Eq. (4.1)."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    w_ = lambda r: float(r["gm"].pi[0]) + r["ode"]["b"]               # measured weight of a Heun run

    groups = [
        ("P1 plain Langevin, $\\Delta=12$",   [(r["pred"], r["meas"], r["se"]) for r in P1], OI["blue"]),
        ("P1 barrier sweep (descriptive)",    [(r["pred"], r["meas"], r["se"]) for r in P1_SW], OI["grey"]),
        ("P2 Heun, VE, $d=1$ sweep",          [(r["w_fr"], w_(r), r["ode"]["se"]) for r in B2], OI["orange"]),
        ("P2 Heun, VP",                       [(r["w_fr"], w_(r), r["ode"]["se"]) for r in B2_VP + RED_VP], OI["green"]),
        ("P4 Heun, VE, $d=2,10$ and rule",    [(r["w_fr"], w_(r), r["ode"]["se"]) for r in RED], OI["purple"]),
    ]
    for label, pts, color in groups:
        ax[0].errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], ls="none", marker="o", ms=4, color=color, capsize=2, label=label)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)                                # perfect prediction
    ax[0].set_xlabel("predicted heavy-mode weight"); ax[0].set_ylabel("measured heavy-mode weight"); ax[0].legend(fontsize=8)

    sd1 = [r for r in B2 if r["has_ratio"]]
    sdd = [r for r in RED if r["has_ratio"]]
    for label, pts, color in [("ancestral, $d=1$ sweep", sd1, OI["blue"]), ("ancestral, $d=2,10$ and rule", sdd, OI["purple"])]:
        ax[1].errorbar([r["b_sde"] for r in pts], [r["sde"]["b"] for r in pts], yerr=[r["sde"]["se"] for r in pts], ls="none", marker="o", ms=4,
                       color=color, capsize=2, label=label)
    ax[1].set_xscale("symlog", linthresh=1e-3); ax[1].set_yscale("symlog", linthresh=1e-3)
    lim = np.array([-0.2, 0.2])
    ax[1].plot(lim, lim, "k--", lw=1)                                       # perfect prediction
    ax[1].plot(lim, 2 * lim, "k:", lw=0.8); ax[1].plot(lim, lim / 2, "k:", lw=0.8)    # factor-2 lines
    ax[1].set_xlabel("Eq. (4.1): predicted SDE bias"); ax[1].set_ylabel("measured SDE bias")
    ax[1].legend(fontsize=8); ax[1].set_title("dotted: factor 2", fontsize=12)
    fig.tight_layout(); savefig(fig, "fig_B_predicted_vs_measured")
