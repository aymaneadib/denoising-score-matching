"""Noise schedules (levels 0..N) and the sigma_max rule of Song & Ermon (2019).

VE: a = 1 and c = sigma, geometric from SIG_MIN to sigma_max (Song & Ermon, Sec. 4.1).
VP: linear beta(t) = BMIN + (BMAX - BMIN) t on t in [EPS_T, 1] (Ho et al. 2020, rescaled to [0, 1]),
    a = sqrt(abar(t)), c = sqrt(1 - abar(t)).
Level 0 is always the clean data (a = 1, c = 0).
"""

import numpy as np
import torch


# ---- Constants of the schedules -------------------------------------------------------------------------------------

BMIN, BMAX = 0.1, 20.0     # VP linear schedule beta(t) = BMIN + (BMAX - BMIN) t
EPS_T = 1e-3               # smallest VP time (level 1)
SIG_MIN = 0.01             # smallest VE noise level (also the level of plain Langevin)


# ---- VP schedule ----------------------------------------------------------------------------------------------------

def abar_vp(t):
    """Cumulative signal level abar(t) = exp(-int_0^t beta) for the linear VP schedule."""
    return np.exp(-(BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2))


def beta_vp(t):
    """Linear VP noise rate beta(t) = 0.1 + 19.9 t."""
    return BMIN + (BMAX - BMIN) * t


# ---- Discrete ladder of levels --------------------------------------------------------------------------------------

class Sched:
    """Levels 0..N as arrays of length N+1: a and c (level 0 is clean: a = 1, c = 0).

    VE: a = 1 and c geometric from sig_min to sig_max.
    VP: a = sqrt(abar), c = sqrt(1 - abar) on a uniform grid of t; VP also stores t, alpha = abar_i / abar_{i-1}
        and beta = 1 - alpha (index 0 of alpha and beta is unused).
    """

    def __init__(self, kind, N, sig_max=None, sig_min=SIG_MIN):
        assert kind in ("ve", "vp") and N >= 2
        self.kind, self.N = kind, N

        if kind == "ve":
            self.a = np.ones(N + 1)
            self.c = np.concatenate([[0.0], np.exp(np.linspace(np.log(sig_min), np.log(sig_max), N))])
            self.t = None
        else:
            self.t = np.concatenate([[0.0], EPS_T + np.arange(N) / (N - 1) * (1 - EPS_T)])
            abar = abar_vp(self.t)
            self.a, self.c = np.sqrt(abar), np.sqrt(1 - abar)
            self.alpha = np.ones(N + 1)
            self.alpha[1:] = abar[1:] / abar[:-1]
            self.beta = 1 - self.alpha

        self.c[0] = 0.0

    def lev(self, i):
        """Level i as the pair (a, c)."""
        return float(self.a[i]), float(self.c[i])


# ---- Top noise level ------------------------------------------------------------------------------------------------

def sigma_max_rule(gm, g, n=1000):
    """Song & Ermon technique 1: sigma_max = largest pairwise distance between data points (n exact samples of gm)."""
    x = gm.sample_p((n,), g)
    return float(torch.cdist(x, x).max())
