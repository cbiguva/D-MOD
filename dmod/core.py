"""Operators, the EDM denoiser wrapper, noise streams and metrics."""
import os
import pickle
import sys

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDM = os.path.join(REPO, "third_party", "edm")
if EDM not in sys.path:
    sys.path.insert(0, EDM)  # dnnlib / torch_utils are needed to unpickle the priors

KSPACE_SCALE = 0.00030185204  # fastMRI brain k-space scale of the prepared data
LABELS = {"t2": 0, "t1": 1, "flair": 8}  # class labels of the brain prior; the knee prior is unconditional
WEIGHTS = {"brain": os.path.join(REPO, "weights", "fastmri_score_model.pkl"),
           "knee": os.path.join(REPO, "weights", "kneemri_score_model.pkl")}


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_prior(device, path=WEIGHTS["brain"]):
    """The EDM network (EMA weights) of a prior pickle; path = WEIGHTS["brain"] or WEIGHTS["knee"]."""
    net = load_pickle(path)["ema"].to(device).eval().requires_grad_(False)
    return net


# ------------------------------------------------------------------
# Sampling mask: 1D variable-density Cartesian (fastMRI brain and knee)
# ------------------------------------------------------------------
def gaussian_mask_1d(W, acc, acs=12, sigma_scale=0.4, seed=42):
    rng = np.random.RandomState(seed)
    cx = W // 2
    x = np.linspace(-1, 1, W)
    pdf = np.exp(-x**2 / (2 * sigma_scale**2))
    acs_start, acs_end = cx - acs // 2, cx + acs // 2
    pdf[acs_start:acs_end] = 0
    pdf /= pdf.sum()
    pdf *= max(int(W / acc) - acs, 0)
    mask = rng.rand(W) < pdf
    mask[acs_start:acs_end] = 1
    return torch.tensor(mask.astype(np.float32))


def poisson_disk_mask_2d(H, W, acc, acs=12, sigma_scale=0.16, center_power=2.5, seed=42, search_iters=16):
    """2D variable-density Poisson-disk mask (Calgary-Campinas), minimum distance found by bisection; (H, W) float mask."""
    np.random.seed(seed)
    cy, cx = H // 2, W // 2
    y0, x0 = cy - acs // 2, cx - acs // 2
    target = int(round(H * W / acc))
    acs_area = acs * acs
    target = acs_area + max(target - acs_area, 0)
    Y, X = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    pdf = np.exp(-(X**2 + Y**2) / (2 * sigma_scale**2)) ** center_power
    pdf[y0:y0 + acs, x0:x0 + acs] = 0
    pdf = pdf / (pdf.max() + 1e-12)
    cy_, cx_ = np.where(pdf > 0)
    w = pdf[cy_, cx_] + 1e-12
    order = np.argsort(-np.log(np.random.rand(len(w)) + 1e-12) / w)
    cy_, cx_ = cy_[order], cx_[order]

    def make(radius, stop):
        m = np.zeros((H, W), bool)
        m[y0:y0 + acs, x0:x0 + acs] = True
        forbidden = np.zeros((H, W), bool)
        r = int(np.ceil(radius))
        dy, dx = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
        disk = dy**2 + dx**2 <= radius**2
        dy, dx = dy[disk], dx[disk]
        n = acs_area
        for y, x in zip(cy_, cx_):
            if stop and n >= target:
                break
            if forbidden[y, x] or m[y, x]:
                continue
            m[y, x] = True
            n += 1
            yy, xx = y + dy, x + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            forbidden[yy[ok], xx[ok]] = True
        return m, n

    lo, hi, best = 0.0, max(H, W) / 4.0, 0.0
    for _ in range(search_iters):
        mid = 0.5 * (lo + hi)
        if make(mid, False)[1] >= target:
            best, lo = mid, mid
        else:
            hi = mid
    return make(best, True)[0].astype(np.float32)


# ------------------------------------------------------------------
# SENSE operator, batched over the first dimension
# ------------------------------------------------------------------
def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def ifft2c(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def _dot(a, b):
    return torch.real(torch.conj(a) * b).flatten(1).sum(1)


class Sense:
    """coils: (B, C, H, W); mask: broadcastable to it; images: (B, 1, H, W)."""

    def __init__(self, coils, mask):
        self.coils = coils
        self.mask = mask

    def forward(self, x):
        return self.mask * fft2c(self.coils * x)

    def adjoint(self, k):
        return torch.sum(torch.conj(self.coils) * ifft2c(k), dim=1, keepdim=True)

    def normal(self, x):
        return self.adjoint(self.forward(x))

    def project(self, x):
        return torch.sum(torch.conj(self.coils) * self.coils * x, dim=1, keepdim=True)

    def solve(self, rhs, x0, eta2, sigma2, iters, tol=1e-2):
        """CG on (A^H A / eta2 + I / sigma2) x = rhs, with step sizes per batch element."""
        lhs = lambda v: self.normal(v) / eta2 + v / sigma2
        view = (-1, 1, 1, 1)
        eps = 1e-10
        x = x0
        r = rhs - lhs(x0)
        p = r
        rr = _dot(r, r)
        active = torch.ones_like(rr, dtype=torch.bool)
        for _ in range(iters):
            Ap = lhs(p)
            alpha = (rr / (_dot(p, Ap) + eps)) * active
            x = x + alpha.view(view) * p
            r = r - alpha.view(view) * Ap
            rr_new = _dot(r, r)
            active = active & (torch.sqrt(rr_new + eps) >= tol)
            if not active.any():
                break
            beta = rr_new / (rr + eps)
            p = r + beta.view(view) * p
            rr = rr_new
        return x


# ------------------------------------------------------------------
# Denoiser and per-element noise
# ------------------------------------------------------------------
class Denoiser:
    def __init__(self, net, contrast, chunk=32):
        self.net = net
        self.chunk = chunk
        # The knee prior is unconditional (label_dim 0): no class label.
        self.labels = torch.eye(net.label_dim, device=next(net.parameters()).device)[LABELS[contrast]] if net.label_dim else None
        self.calls = 0

    def __call__(self, x, sigma):
        self.calls += x.shape[0]
        out = []
        for c in x.split(self.chunk):
            s = torch.as_tensor(sigma, device=c.device, dtype=torch.float64).expand(c.shape[0])
            lab = None if self.labels is None else self.labels.expand(c.shape[0], -1)
            out.append(self.net(c, s, lab).to(torch.float64))
        return torch.cat(out)


def make_generators(seeds, device):
    return [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]


def randn(gens, shape, dtype, device):
    """One independent stream per batch element, so results do not depend on batching."""
    return torch.stack([torch.randn(shape, dtype=dtype, device=device, generator=g) for g in gens])


def to_complex(x):
    return torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous()).unsqueeze(1).to(torch.complex64)


def to_realimag(x):
    return torch.cat((x.real, x.imag), dim=1)


def edm_sigmas(T, sigma_max, sigma_min, rho, device):
    idx = torch.arange(T, dtype=torch.float64, device=device)
    t = (sigma_max ** (1 / rho) + idx / (T - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([t, torch.zeros_like(t[:1])])


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def normalize(x):
    n = torch.linalg.vector_norm(x.flatten(1), dim=1).view(-1, 1, 1, 1)
    return x / n


def score(rec, gt):
    """rec, gt: 2D complex numpy arrays, each unit norm. PSNR / SSIM on magnitudes, data range = max |gt|."""
    g, r = np.abs(gt), np.abs(rec)
    dr = g.max()
    return {
        "psnr": float(psnr(g, r, data_range=dr)),
        "ssim": float(ssim(g, r, data_range=dr)),
        "nrmse": float(np.linalg.norm(g - r) / np.linalg.norm(g)),
    }
