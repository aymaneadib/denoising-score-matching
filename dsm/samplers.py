"""Samplers driven by a score function sf(x, a, c) (Sec. 2 and Sec. 3).

    annealed_langevin   Langevin on a ladder of levels (Song & Ermon Alg. 1); one level = plain Langevin
    run_sampler         plain Langevin at SIG_MIN, reverse diffusion, ancestral, Heun (probability-flow ODE), predictor-corrector

All steps of `run_sampler` act on tensors of shape (S, n, d): S independent batches of n chains in d dimensions.
References: Song et al. (2021) Eqs. 43-47 and Algs. 4-5; Ho et al. (2020) Alg. 2.
"""

import math

import torch

from .schedules import SIG_MIN, Sched, beta_vp


# ---- Score functions ------------------------------------------------------------------------------------------------

def exact(gm):
    """Score function sf(x, a, c) of the exact marginals of the mixture gm."""
    return lambda x, a, c: gm.score(x, a, c)


# ---- Annealed Langevin on a ladder (Sec. 3.2) -----------------------------------------------------------------------

def annealed_langevin(score_fn, x0, eps, T, sigmas, g):
    """Langevin updates  x <- x + (alpha / 2) s + sqrt(alpha) z  with  alpha = eps * sigma_i^2 / sigma_L^2
    (ALD, Song & Ermon Alg. 1): T steps at each level of `sigmas` in turn. score_fn(x, sigma); x0 has shape (n, d).
    A single level gives plain Langevin."""
    x = x0.clone()
    for sg in sigmas:
        alpha = eps * sg ** 2 / sigmas[-1] ** 2
        for _ in range(T):
            x = x + 0.5 * alpha * score_fn(x, sg) + math.sqrt(alpha) * torch.randn(x.shape, generator=g)
    return x


# ---- One step of each scheme ----------------------------------------------------------------------------------------

def pred_step(method, kind, sc, i, x, s, z):
    """One stochastic predictor step from level i to level i-1.
    x = state, s = score, z = fresh noise; method is "rd" (reverse diffusion, Song et al. Eq. 46)
    or "anc" (ancestral, Song et al. Eq. 47 / DDPM Alg. 2). No noise is added at the last step."""
    last = (i == 1)

    if kind == "ve":
        d = sc.c[i] ** 2 - sc.c[i - 1] ** 2                     # variance removed at this step
        if method == "rd":  return x + d * s + (0.0 if last else math.sqrt(d) * z)
        if method == "anc": return x + d * s + (0.0 if last else math.sqrt(sc.c[i - 1] ** 2 * d / sc.c[i] ** 2) * z)
    else:
        al, be = sc.alpha[i], sc.beta[i]
        if method == "rd":  return (2 - math.sqrt(al)) * x + be * s + (0.0 if last else math.sqrt(be) * z)
        if method == "anc": return (x + be * s) / math.sqrt(al) + (0.0 if last else math.sqrt(be) * z)

    raise ValueError(method)


def heun_step(kind, sc, i, x, sf):
    """Heun (explicit trapezoid) step of the probability-flow ODE dx = [f - g^2 s / 2] dt from level i to i-1
    (2 score evaluations)."""
    a, c = sc.lev(i)
    a2, c2 = sc.lev(i - 1)
    s1 = sf(x, a, c)

    if kind == "ve":
        # with tau = sigma^2 the backward flow is dx/dtau = +s/2
        d = sc.c[i] ** 2 - sc.c[i - 1] ** 2
        x_pred = x + 0.5 * d * s1
        s2 = sf(x_pred, a2, c2)
        return x + 0.25 * d * (s1 + s2)

    # VP: dx/dt = -beta(t)/2 (x + s), integrated backwards in t
    h = sc.t[i] - sc.t[i - 1]
    F1 = -0.5 * beta_vp(sc.t[i]) * (x + s1)
    x_pred = x - h * F1
    s2 = sf(x_pred, a2, c2)
    F2 = -0.5 * beta_vp(sc.t[i - 1]) * (x_pred + s2)
    return x - 0.5 * h * (F1 + F2)


def _znorm(z):
    """Mini-batch mean of the Euclidean norm, one value per batch: (S, n, d) -> (S, 1, 1) (Song et al. 2021, App. G)."""
    return z.norm(dim=-1).mean(dim=1).reshape(-1, 1, 1)


def corr_eps(sc, kind, i, r, z, gs):
    """Corrector step size of Song et al. Algs. 4/5: eps = 2 alpha_i (r ||z|| / ||g||)^2 with mini-batch mean norms,
    shape (S, 1, 1); alpha_i = 1 for VE."""
    al = 1.0 if kind == "ve" else sc.alpha[i]
    return 2 * al * (r * _znorm(z) / _znorm(gs)) ** 2


# ---- Driver ---------------------------------------------------------------------------------------------------------

def run_sampler(name, gm, sf, kind, nfe, param, S, n, g, sig_max, init_shift=0.0, exact_prior=False):
    """Run one sampler on S independent batches of n chains. Returns x of shape (S, n, d).

    name       : "langevin" (plain, at SIG_MIN), "rd" (reverse diffusion), "anc" (ancestral), "heun" (ODE) or "pc" (predictor-corrector)
    sf         : score function sf(x, a, c);   kind: "ve" or "vp";   nfe: number of score evaluations
    param      : step factor of plain Langevin (alpha = param * variance) or signal-to-noise ratio r of pc; ignored otherwise
    sig_max    : top noise level of the VE schedule and std of the VE prior
    init_shift : plain Langevin only, mean shift of the prior along e_1
    exact_prior: start from the exact top-level marginal instead of the paper's prior (diagnostic of prior mismatch)
    """
    d = gm.d
    noise = lambda: torch.randn(S, n, d, generator=g)

    # ---- plain Langevin at the smallest level, started from N(init_shift e_1, sig_max^2 I) ----
    if name == "langevin":
        a, c = 1.0, SIG_MIN
        alpha = param * gm.var(a, c)
        x = sig_max * noise()
        x[..., 0] += init_shift
        for _ in range(nfe):
            x = x + 0.5 * alpha * sf(x, a, c) + math.sqrt(alpha) * noise()
        return x

    # ---- samplers that walk down a schedule from the top level ----
    prior_sd = sig_max if kind == "ve" else 1.0

    def initial_state(sc):
        """Initial state (S, n, d): exact top-level marginal if exact_prior, else the paper's prior."""
        return gm.sample_q((S, n), *sc.lev(sc.N), g) if exact_prior else prior_sd * noise()

    if name in ("rd", "anc"):                                   # one score evaluation per level
        sc = Sched(kind, nfe, sig_max)
        x = initial_state(sc)
        for i in range(nfe, 0, -1):
            a, c = sc.lev(i)
            x = pred_step(name, kind, sc, i, x, sf(x, a, c), noise())
        return x

    if name == "heun":                                          # two score evaluations per level
        N = nfe // 2
        sc = Sched(kind, N, sig_max)
        x = initial_state(sc)
        for i in range(N, 0, -1):
            x = heun_step(kind, sc, i, x, sf)
        return x

    if name == "pc":                                            # corrector (Langevin step) then reverse-diffusion predictor
        N = nfe // 2
        sc = Sched(kind, N, sig_max)
        x = initial_state(sc)
        for i in range(N, 0, -1):
            a, c = sc.lev(i)
            z = noise()
            gs = sf(x, a, c)
            eps = corr_eps(sc, kind, i, param, z, gs)
            x = x + eps * gs + torch.sqrt(2 * eps) * z
            x = pred_step("rd", kind, sc, i, x, sf(x, a, c), noise())
        return x

    raise ValueError(name)
