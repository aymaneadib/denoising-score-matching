"""Printed numbers. Every number quoted in a comment of the notebook is printed by one of these functions.

One function per notebook cell that prints, named after the experiment and the stage: `*_predictions` before the runs,
`*_results` after them.
"""

import numpy as np


# ---- Sec. 3 ---------------------------------------------------------------------------------------------------------

def sampler_check(ratios, weights):
    """Sec. 3.3: single-Gaussian variance ratios and the heavy weight (+- SE) of each sampler family."""
    print("single Gaussian, variance ratio (should be 1):", ratios)
    for k, (w, se) in weights.items():
        print(f"{k}: heavy weight {w:.3f} +- {se:.3f}")


# ---- B1: plain Langevin (P1) ----------------------------------------------------------------------------------------

def p1_predictions(rows):
    """One line per setting: sigma_max, separatrix, barrier and the predicted weight at m = 0."""
    for s in dict.fromkeys(r["setting"] for r in rows):
        block = [r for r in rows if r["setting"] == s]
        print(f"P1 {s}: sigma_max = {block[0]['smax']:.2f}, separatrix x_v = {block[0]['xv']:.3f}, barrier {block[0]['barrier']:.1f} nats, "
              f"predicted weight at m = 0: {[r['pred'] for r in block if r['m'] == 0][0]:.3f}")


def p1_results(P1, SW, settings, sweep_deltas):
    """Largest deviation and |z| of each main setting, largest deviation of each Delta of the sweep."""
    for s in settings:
        R_ = [r for r in P1 if r["setting"] == s]
        print(f"P1 {s}: max |bias| = {max(abs(r['bias']) for r in R_):.4f}, max |z| = {max(abs(r['z']) for r in R_):.1f}")
    for dl in sweep_deltas:
        R_ = [r for r in SW if r["setting"][1] == dl]
        print(f"sweep Delta={dl} (barrier {R_[0]['barrier']:.1f} nats): max |bias| = {max(abs(r['bias']) for r in R_):.3f}")


# ---- B2: prior and top noise level (P2, P3) -------------------------------------------------------------------------

def b2_predictions(B2, B2_VP, settings, ratios):
    """Frozen bias, R, Eq. (4.1) and TV bound at every level of each setting; VP frozen bias and TV bound."""
    for s in settings:
        R_ = [r for r in B2 if r["setting"] == s]
        print(f"B2 (D, pi1) = {s}: sigma_c = {R_[0]['sc']:.2f}; at sigma_top/sigma_c = {ratios}:")
        print(f"   frozen bias {[round(r['b_fr'], 3) for r in R_]}")
        print(f"   R           {[round(r['R'], 2) for r in R_]}")
        print(f"   Eq. (4.1)   {[round(r['b_sde'], 4) for r in R_]}")
        print(f"   TV bound    {[round(r['tv'], 3) for r in R_]}")
    for r in B2_VP:
        print(f"VP {r['setting']}: frozen bias {r['b_fr']:+.4f}, TV bound {r['tv']:.4f}")


def b2_results(B2, B2_VP, settings):
    """Per-level statistics of each setting, then the summary numbers quoted in the comment of B2."""
    for s in settings:
        R_ = [r for r in B2 if r["setting"] == s]
        print(f"{s}: ODE-frozen z over levels {[round(r['z_ode'], 1) for r in R_]}; net of control {[round(r['z_ode_net'], 1) for r in R_]}")
        print(f"   SDE/Eq.(4.1) ratio {[None if r['ratio_sde'] is None else round(r['ratio_sde'], 2) for r in R_]}")
        print(f"   kappa {[None if r['kappa'] is None else round(r['kappa'], 3) for r in R_]}  vs 1-R {[round(1 - r['R'], 3) for r in R_]}")
        print(f"   TV z (Heun) {[round(r['tv_z_ode'], 1) for r in R_]}; (ancestral) {[round(r['tv_z_sde'], 1) for r in R_]}")

    for s in settings:
        R_ = [r for r in B2 if r["setting"] == s]
        print(f"SUMMARY {s}: max |ODE - frozen| = {max(abs(r['ode']['b'] - r['b_fr']) for r in R_):.4f}, "
              f"max |z| = {max(abs(r['z_ode']) for r in R_):.1f}, SE of a point = {np.mean([r['ode']['se'] for r in R_]):.4f}; "
              f"max |Heun control| = {max(abs(r['ode0']['b']) for r in R_):.4f}, max |ancestral control| = {max(abs(r['sde0']['b']) for r in R_):.4f}; "
              f"max TV z = {max(max(r['tv_z_ode'], r['tv_z_sde']) for r in R_):.1f}; "
              f"TV/|frozen| (where frozen bias >= 0.01) = {[round(r['tv'] / abs(r['b_fr']), 1) for r in R_ if abs(r['b_fr']) >= 0.01]}")
        print(f"   ratio levels {[(r['ratio'], round(r['ratio_sde'], 2), round(r['ratio_se'], 2)) for r in R_ if r['has_ratio']]}")
        print(f"   kappa +- SE {[(r['ratio'], round(r['kappa'], 3), round(r['kappa_se'], 3)) for r in R_ if r['has_kappa']]}")
        print(f"   Eq41 bias {[(r['ratio'], round(r['b_sde'], 4)) for r in R_]}; SDE bias {[(r['ratio'], round(r['sde']['b'], 4)) for r in R_]}")
    print("SUMMARY VP: max |z| =", round(max(abs(r['z_ode']) for r in B2_VP), 1), "; max |frozen| =", round(max(abs(r['b_fr']) for r in B2_VP), 4))
    print("SUMMARY z points:", sum(1 for r in B2), "levels; |z|>2:", sum(1 for r in B2 if abs(r['z_ode']) > 2))


# ---- B2b: reduction to one dimension (P4) ---------------------------------------------------------------------------

def p4_predictions(RED, settings):
    """The paper's sigma_max rule point of each real d: sigma_max / sigma_c, R, frozen bias, Eq. (4.1), TV."""
    for s in settings:
        for r in [r for r in RED if r["setting"] == s and r["kind"] == "rule"]:
            print(f"rule point {s}, d = {r['d']}: sigma_max = {r['st']:.2f} = {r['ratio']:.1f} sigma_c; R = {r['R']:.2f}; "
                  f"frozen bias {r['b_fr']:+.4f}; Eq. (4.1) {r['b_sde']:+.4f}; TV {r['tv']:.4f}")


def p4_results(RED, RED_VP, settings):
    """Rule points and grid levels of each setting, then the summary numbers quoted in the comment of B2b."""
    for s in settings:
        for r in [r for r in RED if r["setting"] == s and r["kind"] == "rule"]:
            print(f"rule {s} d={r['d']}: sigma_max {r['st']:.2f}; ODE bias {r['ode']['b']:+.4f} (frozen {r['b_fr']:+.4f}, z {r['z_ode']:+.1f}); "
                  f"SDE bias {r['sde']['b']:+.4f} (Eq. 4.1 {r['b_sde']:+.4f}, ratio {r['ratio_sde'] if r['ratio_sde'] is None else round(r['ratio_sde'], 2)})")
        for r in [r for r in RED if r["setting"] == s and r["kind"] == "grid"]:
            print(f"grid {s} d={r['d']} level {r['ratio']}: ODE z {r['z_ode']:+.1f} (vs d=1: {r['zd_ode']:+.1f}); SDE vs d=1: {r['zd_sde']:+.1f}")

    ode_pts = [r for r in RED if r["d"] > 1]
    print(f"SUMMARY ODE points d>1: {len(ode_pts)}, max |z| = {max(abs(r['z_ode']) for r in ode_pts):.1f}, "
          f"n(|z|>2) = {sum(abs(r['z_ode']) > 2 for r in ode_pts)}, mean SE = {np.mean([r['ode']['se'] for r in ode_pts]):.4f}")
    w = max(ode_pts, key=lambda r: abs(r['z_ode']))
    print("   worst:", w['setting'], w['d'], w['kind'], w['ratio'], round(w['z_ode'], 1))
    grid_pts = [r for r in RED if r["kind"] == "grid"]
    print(f"   vs d=1: ODE max |z| = {max(abs(r['zd_ode']) for r in grid_pts):.1f}, SDE max |z| = {max(abs(r['zd_sde']) for r in grid_pts):.1f}, "
          f"comparisons {len(grid_pts)} each")
    rule = [r for r in RED if r["kind"] == "rule"]
    rule_pts = [r for r in rule if r["d"] > 1]
    print(f"   rule d>1: max |z| ODE = {max(abs(r['z_ode']) for r in rule_pts):.1f}; "
          f"sigma_max/sigma_c in [{min(r['ratio'] for r in rule):.1f}, {max(r['ratio'] for r in rule):.1f}]; "
          f"R in [{min(r['R'] for r in rule):.2f}, {max(r['R'] for r in rule):.2f}]; "
          f"frozen bias in [{min(r['b_fr'] for r in rule):.4f}, {max(r['b_fr'] for r in rule):.4f}]; "
          f"Eq41 in [{min(r['b_sde'] for r in rule):.4f}, {max(r['b_sde'] for r in rule):.4f}]; "
          f"ratio_sde in [{min(r['ratio_sde'] for r in rule_pts):.2f}, {max(r['ratio_sde'] for r in rule_pts):.2f}], "
          f"SE in [{min(r['ratio_se'] for r in rule_pts):.2f}, {max(r['ratio_se'] for r in rule_pts):.2f}]; "
          f"SDE bias in [{min(r['sde']['b'] for r in rule_pts):.4f}, {max(r['sde']['b'] for r in rule_pts):.4f}]")
    print("   VP: max |z| =", round(max(abs(r['z_ode']) for r in RED_VP), 1))


# ---- Registry -------------------------------------------------------------------------------------------------------

def registry_summary(reg):
    """Median and largest |z| over the rows that test the frozen-limit and ODE predictions (not descriptive, not P3a/P3d)."""
    z = [r for r in reg if r["stat"] == "z" and not r["descriptive"] and r["id"] not in ("P3a", "P3d")]
    print(f"SUMMARY table rows (z, frozen-limit/ODE predictions): {len(z)}, median |z| = {np.median([abs(r['value']) for r in z]):.1f}, "
          f"max |z| = {max(abs(r['value']) for r in z):.1f}")
