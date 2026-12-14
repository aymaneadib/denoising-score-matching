"""Registry of predictions: one row per test, comparing a prediction fixed before the runs with its measurement.

A row is reported either as a z-score (stat "z", value = (measured - predicted) / SE) or as a ratio (stat "ratio",
value = measured / predicted). Descriptive rows carry no claim. The `record_*` functions pick, for each setting, the
worst case of the experiment (largest |z| or deviation) and add it to the registry.
"""

import math

from .metrics import zscore


class Registry(list):
    """List of test rows (dicts), filled by the experiments of Sec. 4."""

    def add(self, pid, setting, statement, predicted, measured, se, stat, value, note="", descriptive=False):
        """Record one row: stat is "z" (value = (measured - predicted) / SE) or "ratio" (value = measured / predicted)."""
        self.append(dict(id=pid, setting=setting, statement=statement, predicted=predicted, measured=measured,
                         se=float(se), stat=stat, value=None if value is None else float(value), note=note,
                         descriptive=descriptive))


# ---- B1: plain Langevin (P1) ----------------------------------------------------------------------------------------

def record_p1(reg, P1, SW, settings, sweep_deltas):
    """P1 rows (worst shift of each main setting) and descriptive barrier-sweep rows (worst shift of each Delta)."""
    for s in settings:
        R_ = [r for r in P1 if r["setting"] == s]
        w = max(R_, key=lambda r: abs(r["z"]))
        reg.add("P1", f"d={s[0]}, D={s[1]}, pi1={s[2]}",
                "plain Langevin returns the prior mass beyond the separatrix (worst of the shifts)",
                f"{w['pred']:.4f} (m={w['m']})", f"{w['meas']:.4f}", w["se"], "z", w["z"],
                note=f"largest abs bias over the {len(R_)} shifts: {max(abs(r['bias']) for r in R_):.4f}")
    for dl in sweep_deltas:
        R_ = [r for r in SW if r["setting"][1] == dl]
        w = max(R_, key=lambda r: abs(r["bias"]))
        reg.add("P1 sweep", f"d=10, D={dl}, pi1=0.9",
                "descriptive: same formula as the barrier is lowered (worst of 3 shifts)",
                f"{w['pred']:.4f} (m={w['m']})", f"{w['meas']:.4f}", w["se"], "z", w["z"],
                note=f"barrier {w['barrier']:.1f} nats", descriptive=True)


# ---- B2: prior and top noise level (P2, P3) -------------------------------------------------------------------------

def record_b2(reg, B2, B2_VP, settings, kappa_max, hold):
    """P2 (ODE = frozen bias), P2 control, P3a (TV bound), P3c (ratio to Eq. 4.1, descriptive), P3d (kappa bound),
    and P2 VP rows."""
    for s in settings:
        R_ = [r for r in B2 if r["setting"] == s]
        st_ = f"D={s[0]}, pi1={s[1]}, d=1"

        w = max(R_, key=lambda r: abs(r["z_ode"]))
        reg.add("P2", st_, "ODE bias = frozen bias at every sigma_top (worst level)",
                f"{w['b_fr']:+.4f}", f"{w['ode']['b']:+.4f}", w["ode"]["se"], "z", w["z_ode"],
                note=f"worst level sigma_top/sigma_c = {w['ratio']}; "
                     f"largest abs deviation {max(abs(r['ode']['b'] - r['b_fr']) for r in R_):.4f}; "
                     f"net of control: worst z = {max(R_, key=lambda r: abs(r['z_ode_net']))['z_ode_net']:+.1f}")

        w0 = max(R_, key=lambda r: abs(r["ode0"]["b"]))
        reg.add("P2 control", st_, "exact top-level prior: ODE bias is 0 (worst level)",
                "+0.0000", f"{w0['ode0']['b']:+.4f}", w0["ode0"]["se"], "z", zscore(w0["ode0"]["b"], w0["ode0"]["se"]),
                note=f"level {w0['ratio']}; ancestral control: largest abs bias {max(abs(r['sde0']['b']) for r in R_):.4f}")

        r_, k = max(((r, k) for r in R_ for k in ("ode", "sde")), key=lambda t: t[0]["tv_z_" + t[1]])
        reg.add("P3a", st_, "abs bias <= TV bound + discretization margin (worst of levels and samplers)",
                f"{r_['tv']:.4f}", f"{abs(r_[k]['b']):.4f}", math.hypot(r_[k]["se"], r_[k + "0"]["se"]), "z", r_["tv_z_" + k],
                note=f"{'Heun' if k == 'ode' else 'ancestral'} at level {r_['ratio']}; z is of (abs bias - TV - abs control bias)")

        for r in R_:
            if r["has_ratio"]:
                reg.add("P3c", st_, f"SDE bias / Eq. (4.1) at sigma_top/sigma_c = {r['ratio']} (R = {r['R']:.2f})",
                        f"{r['b_sde']:+.4f}", f"{r['sde']['b']:+.4f}", r["ratio_se"], "ratio", r["ratio_sde"],
                        note=f"in [{hold[0]}, {hold[1]}]: {hold[0] <= r['ratio_sde'] <= hold[1]}; "
                             f"net of the exact-prior control: ratio {(r['sde']['b'] - r['sde0']['b']) / r['b_sde']:.2f}",
                        descriptive=True)

        low = [r for r in R_ if r["ratio"] <= 0.5 and r["has_kappa"]]
        if low:
            w = max(low, key=lambda r: r["kappa"])
            reg.add("P3d", st_, f"below sigma_c/2 the SDE removes at most {kappa_max:.0%} of the frozen bias (worst level)",
                    f"kappa <= {kappa_max}", f"kappa = {w['kappa']:+.3f}", w["kappa_se"], "z", (w["kappa"] - kappa_max) / w["kappa_se"],
                    note=f"level {w['ratio']}; z is of (kappa - kappa_max), negative = below the bound")

    for r in B2_VP:
        reg.add("P2 VP", f"D={r['setting'][0]}, pi1={r['setting'][1]}, d=1", "VP: ODE bias = frozen bias of the VP prior",
                f"{r['b_fr']:+.4f}", f"{r['ode']['b']:+.4f}", r["ode"]["se"], "z", r["z_ode"],
                note=f"ancestral {r['sde']['b']:+.4f}; Heun exact prior {r['ode0']['b']:+.4f}")


# ---- B2b: reduction to one dimension (P4) ---------------------------------------------------------------------------

def record_p4(reg, RED, RED_VP, settings, dims):
    """P4 ODE (worst grid level of each d), P4 SDE (ratio at 2 sigma_c, descriptive), P4 rule and P4 VP rows."""
    for s in settings:
        st_ = f"D={s[0]}, pi1={s[1]}"
        for d in dims:
            G = [r for r in RED if r["setting"] == s and r["kind"] == "grid" and r["d"] == d]
            w = max(G, key=lambda r: abs(r["z_ode"]))
            r2 = next(r for r in G if r["ratio"] == 2)
            reg.add("P4 ODE", f"{st_}, d={d}", "ODE bias = frozen bias at sigma_top/sigma_c in {0.5, 2, 8} (worst level)",
                    f"{w['b_fr']:+.4f}", f"{w['ode']['b']:+.4f}", w["ode"]["se"], "z", w["z_ode"],
                    note=f"level {w['ratio']}; worst z against the d=1 measurement: {max((r['zd_ode'] for r in G), key=abs):+.1f}")
            reg.add("P4 SDE", f"{st_}, d={d}", "SDE bias / Eq. (4.1) at sigma_top/sigma_c = 2",
                    f"{r2['b_sde']:+.4f}", f"{r2['sde']['b']:+.4f}", r2["ratio_se"], "ratio", r2["ratio_sde"],
                    note=f"z against the d=1 measurement: {r2['zd_sde']:+.1f}", descriptive=True)
        for d in [1] + list(dims):
            r = next(r for r in RED if r["setting"] == s and r["kind"] == "rule" and r["d"] == d)
            sde_txt = (f"SDE bias {r['sde']['b']:+.4f} vs Eq. (4.1) {r['b_sde']:+.4f}: ratio {r['ratio_sde']:.2f} +- {r['ratio_se']:.2f}"
                       if r["has_ratio"] else "SDE: no prediction (R = 1)")
            reg.add("P4 rule", f"{st_}, d={d}", f"ODE at the paper's sigma_max = {r['st']:.2f} ({r['ratio']:.1f} sigma_c, R = {r['R']:.2f})",
                    f"{r['b_fr']:+.4f}", f"{r['ode']['b']:+.4f}", r["ode"]["se"], "z", r["z_ode"], note=sde_txt)
        V = [r for r in RED_VP if r["setting"] == s]
        w = max(V, key=lambda r: abs(r["z_ode"]))
        reg.add("P4 VP", f"{st_}, d in {list(dims)}", "VP: ODE bias = frozen bias of the VP prior (worst d)",
                f"{w['b_fr']:+.4f}", f"{w['ode']['b']:+.4f}", w["ode"]["se"], "z", w["z_ode"], note=f"d = {w['d']}")
