"""The measured quantity: the weight of the heavy mode in a set of samples, its signed bias and its z-score (Sec. 2).

The weight estimate is the mean responsibility of the heavy mode (component 0) under p, which is unbiased for exact
samples. Large runs are pooled over chunks to keep memory low; its standard error is sd(r_1) / sqrt(N).
"""

import math

from .config import gen
from .samplers import exact, run_sampler


# ---- Weight of a set of samples -------------------------------------------------------------------------------------

def heavy_weight(gm, X):
    """Heavy-mode weight per batch, the mean responsibility of the heavy mode under p; X (S, n, d) -> (S,)."""
    return gm.resp(X, 1.0, 0.0)[..., 0].mean(1)


def weight_and_se(gm, X):
    """Heavy-mode weight over all chains of X and its standard error, as floats (mean, SE)."""
    r = gm.resp(X, 1.0, 0.0)[..., 0].double().flatten()
    return r.mean().item(), (r.std() / math.sqrt(r.numel())).item()


def heavy_fraction(X):
    """Fraction of 2-d points in the half-plane x_1 + x_2 > 0 (heavy mode of the toy mixture of Sec. 3.2)."""
    return float((X.sum(-1) > 0).float().mean())


# ---- Pooled runs ----------------------------------------------------------------------------------------------------

def pooled_weight(name, gm, sf, kind, nfe, param, n_total, chunk, seed, sig_max, **kw):
    """Heavy-mode weight pooled over n_total chains of one sampler, run in chunks of `chunk` chains.
    Chunk j draws from gen(seed + j), so two samplers called with the same seed share their prior noise
    (common random numbers). Extra keywords go to run_sampler.
    Returns dict(w, se, n): mean responsibility of the heavy mode, its standard error sd(r_1) / sqrt(N), and N."""
    s1 = s2 = 0.0
    N = 0
    for j in range(math.ceil(n_total / chunk)):
        m = min(chunk, n_total - j * chunk)
        x = run_sampler(name, gm, sf, kind, nfe, param, 1, m, gen(seed + j), sig_max, **kw)
        r = gm.resp(x, 1.0, 0.0)[..., 0].double()
        s1 += r.sum().item(); s2 += (r ** 2).sum().item(); N += r.numel()
    w = s1 / N
    return dict(w=w, se=math.sqrt(max(s2 / N - w * w, 0.0) / N), n=N)


def bias_run(name, gm, kind, nfe, seed, sig_max, n, chunk, exact_prior=False):
    """Signed bias b = weight - pi_1 and its SE for one sampler with the exact score, pooled over n chains.
    Returns dict(b, se)."""
    o = pooled_weight(name, gm, exact(gm), kind, nfe, None, n, chunk, seed, sig_max, exact_prior=exact_prior)
    return dict(b=o["w"] - float(gm.pi[0]), se=o["se"])


# ---- Test statistic -------------------------------------------------------------------------------------------------

def zscore(x, se):
    """z-score x / SE (SE floored to avoid dividing by zero)."""
    return x / max(se, 1e-12)
