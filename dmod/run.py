"""Reconstruct a list of slices with one method and setting, and score every run.

reconstruct() returns unit-norm images per (slice, seed); rows_for() turns them into per-run rows plus one seed = -1 row per
slice holding the average image's scores and its pixel SD (the "avg" columns of Table I).
"""
import hashlib
import json
import time

import numpy as np
import torch

from .core import Denoiser, Sense, gaussian_mask_1d, make_generators, normalize, score
from .methods import METHODS, Ctx

BASE_SEED = 12345
FIELDS = ["contrast", "acc", "method", "config", "subject", "slice", "seed", "psnr", "ssim", "nrmse",
          "pix_sd", "pix_sd_support", "sec_per_run"]


def config_id(method, cfg):
    return method + "_" + hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


@torch.no_grad()
def reconstruct(net, ksp, coils, contrast, acc, method, cfg, seeds, device, max_batch, chunk, mask=None):
    """Returns (n_slices, n_seeds, H, W) unit-norm complex images, ground truth and time per run.

    mask: an (H, W) sampling mask (Calgary-Campinas: core.poisson_disk_mask_2d); None = the 1D Gaussian mask (fastMRI)."""
    n_sl, n_seed = ksp.shape[0], len(seeds)
    H, W = ksp.shape[-2:]
    if mask is None:
        mask = gaussian_mask_1d(W, acc).to(device).view(1, 1, 1, W)
    else:
        mask = torch.as_tensor(mask, dtype=torch.float32).to(device).view(1, 1, H, W)
    items = [(s, j) for s in range(n_sl) for j in range(n_seed)]
    recs = torch.zeros((n_sl, n_seed, H, W), dtype=torch.complex64)
    gts = torch.zeros((n_sl, H, W), dtype=torch.complex64)
    den = Denoiser(net, contrast, chunk)
    fn = METHODS[method]
    elapsed = 0.0

    for start in range(0, len(items), max_batch):
        batch = items[start:start + max_batch]
        sl = torch.tensor([b[0] for b in batch])
        k = ksp[sl].to(device)
        c = coils[sl].to(device)
        m = mask.expand(len(batch), -1, -1, -1)
        full = Sense(c, torch.ones_like(m))
        gt = normalize(full.adjoint(k))
        kus = k * m
        op = Sense(c, m)
        ctx = Ctx(op, op.adjoint(kus), kus, den, make_generators([seeds[b[1]] for b in batch], device), H, W, device)
        tic = time.time()
        out = fn(ctx, **cfg)
        torch.cuda.synchronize(device)
        elapsed += time.time() - tic
        out = normalize(op.project(out.to(torch.complex64)))
        for i, (s, j) in enumerate(batch):
            recs[s, j] = out[i, 0].cpu()
            gts[s] = gt[i, 0].cpu()
    return recs, gts, elapsed / len(items)


def support_mask(gt, frac=0.05):
    g = np.abs(gt)
    return g > frac * g.max()


def rows_for(recs, gts, idx, seeds, meta, sec):
    rows = []
    for s, sl in enumerate(idx):
        gt = gts[s].numpy()
        stack = recs[s]
        for j, seed in enumerate(seeds):
            rows.append({**meta, "slice": sl, "seed": seed, **score(stack[j].numpy(), gt), "pix_sd": "", "pix_sd_support": "",
                         "sec_per_run": sec})
        mean = stack.mean(0).numpy()
        sd = torch.sqrt((torch.abs(stack - stack.mean(0)) ** 2).mean(0)).numpy() if len(seeds) > 1 else np.zeros_like(gt, float)
        sup = support_mask(gt)
        rows.append({**meta, "slice": sl, "seed": -1, **score(mean, gt), "pix_sd": float(sd.mean() / np.abs(gt).max()),
                     "pix_sd_support": float(sd[sup].mean() / np.abs(gt).max()), "sec_per_run": sec})
    return rows
