"""Gaussian mixtures with exact marginals, scores and samples at any noise level (Sec. 2, Eq. 2.1).

For p = sum_k pi_k N(mu_k, s^2 I) and a level (a, c), i.e. x_tilde = a * x + c * eps, the marginal is
    q = sum_k pi_k N(a mu_k, v I),   v = a^2 s^2 + c^2,
so its score is exact:
    grad log q(x) = (sum_k r_k(x) a mu_k - x) / v,   r_k proportional to pi_k N(x; a mu_k, v I).
"""

import math

import numpy as np
import torch


class GMM:
    """Isotropic Gaussian mixture p = sum_k pi_k N(mu_k, s^2 I) with exact marginals at any level (a, c)."""

    def __init__(self, pi, mu, s):
        self.pi = torch.as_tensor(pi, dtype=torch.float64)       # weights, shape (K,)
        self.mu = torch.as_tensor(mu, dtype=torch.float64)       # means, shape (K, d)
        self.s = float(s)                                        # common standard deviation of the components
        self.K, self.d = self.mu.shape

    # ---- densities and scores ----

    def var(self, a, c):
        """Marginal variance v = a^2 s^2 + c^2 of every component at level (a, c)."""
        return (a * self.s) ** 2 + c ** 2

    def _logits(self, x, a, c):
        """log(pi_k N(x; a mu_k, v I)) of shape (..., K); direct squared distances (accurate in float32)."""
        v = self.var(a, c)
        logits = []
        for k in range(self.K):
            m = (a * self.mu[k]).to(x.dtype)
            sq_dist = ((x - m) ** 2).sum(-1)
            logits.append(math.log(float(self.pi[k])) - 0.5 * sq_dist / v - 0.5 * self.d * math.log(2 * math.pi * v))
        return torch.stack(logits, -1)

    def logq(self, x, a, c):
        """Exact log-density of the marginal at level (a, c)."""
        return torch.logsumexp(self._logits(x, a, c), -1)

    def resp(self, x, a=1.0, c=0.0):
        """Responsibilities r_k(x) at level (a, c); at (1, 0) they are the posterior of the mode under p."""
        return torch.softmax(self._logits(x, a, c), -1)

    def score(self, x, a, c):
        """Exact score of q_(a,c): (sum_k r_k a mu_k - x) / v   (Eq. 2.1)."""
        r = self.resp(x, a, c)
        return (r @ (a * self.mu).to(x.dtype) - x) / self.var(a, c)

    # ---- exact samples ----

    def sample_p(self, shape, g, dtype=None):
        """Exact samples from p; shape = leading dims, result (*shape, d); dtype defaults to the current default dtype."""
        dtype = dtype or torch.get_default_dtype()
        comp = torch.multinomial(self.pi.float(), int(np.prod(shape)), replacement=True, generator=g).reshape(shape)
        return self.mu.to(dtype)[comp] + self.s * torch.randn(*shape, self.d, generator=g, dtype=dtype)

    def sample_q(self, shape, a, c, g, dtype=None):
        """Exact samples of the marginal at level (a, c) (forward process applied to exact data)."""
        return a * self.sample_p(shape, g, dtype) + c * torch.randn(*shape, self.d, generator=g, dtype=dtype)


def make_gmm(d, delta, pi1, s=0.25):
    """Two-mode family of Sec. 2: heavy mode (weight pi1) at +delta*s/2 e_1, light mode at -delta*s/2 e_1, std s."""
    mu = np.zeros((2, d))
    mu[0, 0] = delta * s / 2
    mu[1, 0] = -delta * s / 2
    return GMM([pi1, 1 - pi1], mu, s)
