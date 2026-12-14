"""Test statistics derived from a measured row and its predictions (Sec. 4.2 protocol).

Each function reads the measured runs stored in a row (keys "ode", "sde", "ode0", "sde0", each dict(b, se)) and adds
the statistics of the tests to the same row:

    z_ode, z_ode_net    P2: ODE bias against the frozen bias, raw and net of the exact-prior control
    tv_ex_*, tv_z_*     P3a: excess of |bias| over the TV bound plus the control's discretization margin
    ratio_sde, ratio_se P3c: SDE bias over Eq. (4.1), where R < 1 and the prediction is resolvable
    kappa, kappa_se     P3d: fraction of the frozen bias removed by the SDE
    zd_ode, zd_sde      P4: difference with the d = 1 measurement at the same level
"""

import math

from .metrics import zscore


def sweep_rows(P1, P1_SW, main_setting, shifts):
    """Rows of the P1 barrier sweep: the sweep rows plus the main-setting rows at the sweep's shifts."""
    return P1_SW + [r for r in P1 if r["setting"] == main_setting and r["m"] in shifts]


def _sde_ratio(r):
    """P3c: SDE bias over Eq. (4.1), only where R < 1 and the prediction is not negligible (|b_sde| >= 1e-3)."""
    r["has_ratio"] = r["R"] < 1 - 1e-9 and abs(r["b_sde"]) >= 1e-3
    r["ratio_sde"] = r["sde"]["b"] / r["b_sde"] if r["has_ratio"] else None
    r["ratio_se"] = r["sde"]["se"] / abs(r["b_sde"]) if r["has_ratio"] else None


def b2_statistics(r):
    """Statistics of one B2 level (d = 1), from its four runs (ODE, SDE and their exact-prior controls)."""
    # P2: ODE bias against the frozen bias, raw and net of the control (the control carries the discretization error)
    r["z_ode"] = zscore(r["ode"]["b"] - r["b_fr"], r["ode"]["se"])
    r["z_ode_net"] = zscore(r["ode"]["b"] - r["ode0"]["b"] - r["b_fr"], math.hypot(r["ode"]["se"], r["ode0"]["se"]))
    # P3a: excess over the TV bound plus the control's own bias (the discretization margin), in SE of the pair
    for k in ("ode", "sde"):
        se_c = math.hypot(r[k]["se"], r[k + "0"]["se"])
        r["tv_ex_" + k] = abs(r[k]["b"]) - r["tv"]
        r["tv_z_" + k] = zscore(abs(r[k]["b"]) - r["tv"] - abs(r[k + "0"]["b"]), se_c)
    # P3c: SDE bias over Eq. (4.1)
    _sde_ratio(r)
    # P3d and the descriptive smooth growth: fraction of the frozen bias removed by the SDE (where the bias is >= 0.01)
    r["has_kappa"] = abs(r["b_fr"]) >= 0.01
    r["kappa"] = 1 - r["sde"]["b"] / r["b_fr"] if r["has_kappa"] else None
    r["kappa_se"] = r["sde"]["se"] / abs(r["b_fr"]) if r["has_kappa"] else None


def reduction_statistics(r, B2):
    """Statistics of one B2b row (d > 1 or rule point), from its ODE and SDE runs; grid rows are also compared with
    the d = 1 measurement of B2 at the same setting and level."""
    r["z_ode"] = zscore(r["ode"]["b"] - r["b_fr"], r["ode"]["se"])
    _sde_ratio(r)
    ref = [q for q in B2 if q["setting"] == r["setting"] and q["ratio"] == r["ratio"]] if r["kind"] == "grid" else []
    for k in ("ode", "sde"):
        r["zd_" + k] = zscore(r[k]["b"] - ref[0][k]["b"], math.hypot(r[k]["se"], ref[0][k]["se"])) if ref else None
