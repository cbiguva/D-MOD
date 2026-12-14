"""Prepare the Calgary-Campinas slices of Table I(B) from the raw 12-channel .h5 files.

Per volume (3D acquisition; raw k-space is hybrid: readout already inverse-transformed):
  1. complex k-space from the interleaved real/imaginary channels; the partial-Fourier region (zero samples) is set to zero,
  2. full 3D k-space (FFT along the readout, image-domain shift), the partial-Fourier region zeroed again,
  3. coil maps by 3D ESPIRiT with BART (`ecalib -d0 -m1`: one map) from the central 24 x 24 x 24 of the 3D k-space,
  4. the k-space returned to hybrid form along the readout, which becomes the slice axis (2D slices of 218 x 170 or 218 x 180).
The scale is the RSS normalization of the whole volume (torch_utils.misc.rss_normalization). Only the listed slices are kept:
data/calgary_campinas/<volume>.pkl.

Needs BART (https://mrirecon.github.io/bart/; the paper used v1.0.00) with its Python wrapper: pass --bart or set
BART_TOOLBOX_PATH. The volumes are in the 12-channel train/validation set of the Calgary-Campinas public brain MR dataset
(https://sites.google.com/view/calgary-campinas-dataset/home). 3D ESPIRiT takes minutes and several GB per volume:

  python scripts/prepare_calgary.py --raw /path/to/12-channel/Val --bart /path/to/bart --workers 2
"""
import argparse
import concurrent.futures as cf
import json
import os
import pickle
import sys

import h5py
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import methods.core  # noqa: E402,F401  (puts third_party/edm on the path)
from torch_utils.misc import rss_normalization  # noqa: E402

CALIB = 24


def setup_bart(path):
    os.environ["BART_TOOLBOX_PATH"] = os.environ["TOOLBOX_PATH"] = path
    sys.path.insert(0, os.path.join(path, "python"))


def fftnc(x, axes):
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"), axes=axes)


def ifftnc(x, axes):
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"), axes=axes)


def volume(raw, bart):
    """(kspace, smaps), each (slices, 12, H, W) complex: the whole prepared volume."""
    with h5py.File(raw, "r") as f:
        r = f["kspace"][:].astype(np.float32)
    k = np.moveaxis(r[..., ::2] + 1j * r[..., 1::2], -1, 0)  # (coil, ...)
    k = np.transpose(k, (0, 2, 3, 1))
    idx = np.where(np.abs(k[0, 0, :, 0]) < 1)[0]  # partial Fourier: unacquired samples are exactly zero
    pf = max(int(idx[0]) - 1, 0) if len(idx) else None
    if pf is not None:
        k[:, :, pf:, :] = 0.0
    img = ifftnc(fftnc(k, axes=(3,)), axes=(1, 2, 3))
    k = fftnc(np.fft.ifftshift(img, axes=(1, 2)), axes=(1, 2, 3))
    if pf is not None:
        k[:, :, pf:, :] = 0.0
    c = [n // 2 - CALIB // 2 for n in k.shape[1:]]
    calib = np.zeros_like(k)
    win = (slice(None),) + tuple(slice(s, s + CALIB) for s in c)
    calib[win] = k[win]
    smaps = bart(1, "ecalib -d0 -m1", np.moveaxis(calib, 0, -1).astype(np.complex64))
    if smaps.ndim == 5:
        smaps = smaps[..., 0]
    smaps = np.transpose(np.moveaxis(smaps, -1, 0), (3, 0, 1, 2))
    k = ifftnc(np.transpose(k, (3, 0, 1, 2)), axes=(0,))
    return k.astype(np.complex64), smaps.astype(np.complex64)


def prepare(job):
    raw, target, slices, bart_path = job
    if os.path.exists(target):
        return target
    setup_bart(bart_path)
    from bart import bart
    torch.set_num_threads(4)
    k, m = volume(raw, bart)
    scale = float(rss_normalization(torch.from_numpy(k)))
    with open(target + ".tmp", "wb") as f:
        pickle.dump({"kspace": k[slices], "smaps": m[slices], "slice_index": list(slices), "scale": scale}, f, protocol=4)
    os.replace(target + ".tmp", target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the Calgary-Campinas 12-channel .h5 files")
    ap.add_argument("--bart", default=os.environ.get("BART_TOOLBOX_PATH"), help="BART folder (with bart and python/)")
    ap.add_argument("--out", default=os.path.join(REPO, "data", "calgary_campinas"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not a.bart:
        sys.exit("BART not found: pass --bart or set BART_TOOLBOX_PATH")
    os.makedirs(a.out, exist_ok=True)
    items = json.load(open(os.path.join(REPO, "splits", "calgary_campinas_test.json")))["items"]
    missing = [i["file"] for i in items if not os.path.exists(os.path.join(a.raw, i["file"] + ".h5"))]
    if missing:
        sys.exit(f"{len(missing)} listed volumes are not in {a.raw}, e.g. {missing[:3]}")
    jobs = [(os.path.join(a.raw, i["file"] + ".h5"), os.path.join(a.out, i["file"] + ".pkl"), i["slices"], a.bart)
            for i in items]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for n, t in enumerate(ex.map(prepare, jobs), 1):
            print(f"{n}/{len(jobs)} {os.path.basename(t)}", flush=True)


if __name__ == "__main__":
    main()
