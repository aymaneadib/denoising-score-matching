"""Tied denoising autoencoder of Vincent (2011), used by the identity check of Sec. 3.1.

    r(x) = W^T sigmoid(W x + b) + c,    psi(x) = (r(x) - x) / sigma^2 = -grad E(x)   (Vincent Eqs. 12-13)

The model holds M independent copies (leading dimension M of every parameter); here M = 1.
"""

import torch
import torch.nn.functional as F


class TiedDAE:
    """Vincent's tied-weight denoising autoencoder  r(x) = W^T sigmoid(W x + b) + c  (M independent copies)."""

    def __init__(self, M, d, H, g, w0=0.3):
        # w0 = 0.3: larger initial scales made the tied DAE diverge
        self.W = (torch.randn(M, H, d, generator=g) * w0).requires_grad_()     # weights, (M, H, d)
        self.b = (torch.randn(M, 1, H, generator=g) * w0).requires_grad_()     # hidden biases, (M, 1, H)
        self.c = torch.zeros(M, 1, d).requires_grad_()                         # output bias, (M, 1, d)

    def params(self):
        """[W (M,H,d), b (M,1,H), c (M,1,d)]."""
        return [self.W, self.b, self.c]

    def r(self, x):
        """Reconstruction r(x), x (M, N, d)."""
        return torch.sigmoid(x @ self.W.transpose(1, 2) + self.b) @ self.W + self.c

    def psi(self, x, sig):
        """Field (r(x) - x) / sigma^2 = -grad E (Vincent Eq. 13); sig (M, 1, 1)."""
        return (self.r(x) - x) / sig ** 2

    def energy(self, x, sig):
        """Vincent Eq. 12 up to the additive constant log Z:
        E(x) = [ |x|^2 / 2 - <c, x> - sum_j softplus(<W_j, x> + b_j) ] / sigma^2, shape (M, N)."""
        pre = x @ self.W.transpose(1, 2) + self.b
        quadratic = 0.5 * (x ** 2).sum(-1) - (self.c * x).sum(-1)
        return (quadratic - F.softplus(pre).sum(-1)) / sig[..., 0] ** 2


def make_sigma(sig, M):
    """The noise level `sig` as a tensor (M, 1, 1), one entry per model."""
    return torch.full((M, 1, 1), float(sig))
