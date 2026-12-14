"""Prepare the fastMRI brain slices of Table I(A) (test) or the tuning set (validation) from the raw multicoil .h5 files.

Per slice: the k-space is center-cropped to 320 x 320 in the image domain (the readout oversampling; nothing is padded) and
the coil maps are estimated by ESPIRiT (sigpy EspiritCalib, default settings) from the cropped k-space. Only the listed
slices are kept: data/fastmri_brain/<volume>.pkl (test) or data/fastmri_brain_validation/<volume>.pkl.

The volumes are in the official fastMRI brain multicoil validation set (https://fastmri.med.nyu.edu/); splits/*.json give
the archive batch of each file. Put the .h5 files of the listed volumes in one folder:

  python scripts/prepare_fastmri_brain.py --raw /path/to/brain_multicoil_val --split test --workers 8
"""
import argparse
import concurrent.futures as cf
import json
import os
import pickle
import sys

import h5py
import numpy as np
import sigpy.mri
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from methods.core import KSPACE_SCALE  # noqa: E402

SIZE = 320


def crop_kspace(k, size=SIZE):
    """k: (C, H, W) complex numpy. Center-crops in the image domain; never pads."""
    t = torch.from_numpy(k)
    img = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(t, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
    assert img.shape[-2] >= size and img.shape[-1] >= size
    h0 = (img.shape[-2] - size) // 2
    w0 = (img.shape[-1] - size) // 2
    img = img[..., h0:h0 + size, w0:w0 + size]
    return torch.fft.ifftshift(torch.fft.fft2(torch.fft.fftshift(img, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)).numpy()


def prepare(job):
    raw, target, slices = job
    if os.path.exists(target):
        return target
    torch.set_num_threads(2)
    with h5py.File(raw, "r") as h:
        vol = h["kspace"][()]
    k = np.stack([crop_kspace(vol[i]) for i in slices]).astype(np.complex64)
    m = np.stack([sigpy.mri.app.EspiritCalib(k[i], show_pbar=False).run() for i in range(k.shape[0])]).astype(np.complex64)
    with open(target + ".tmp", "wb") as f:
        pickle.dump({"kspace": k, "smaps": m, "slice_index": list(slices), "scale": KSPACE_SCALE}, f, protocol=4)
    os.replace(target + ".tmp", target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the fastMRI brain multicoil validation .h5 files")
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = a.out or os.path.join(REPO, "data", "fastmri_brain" if a.split == "test" else "fastmri_brain_validation")
    os.makedirs(out, exist_ok=True)
    items = json.load(open(os.path.join(REPO, "splits", f"fastmri_brain_{a.split}.json")))["items"]
    missing = [i["file"] for i in items if not os.path.exists(os.path.join(a.raw, i["file"]))]
    if missing:
        sys.exit(f"{len(missing)} listed volumes are not in {a.raw}, e.g. {missing[:3]}")
    jobs = [(os.path.join(a.raw, i["file"]), os.path.join(out, i["file"][:-3] + ".pkl"), i["slices"]) for i in items]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for n, t in enumerate(ex.map(prepare, jobs), 1):
            print(f"{n}/{len(jobs)} {os.path.basename(t)}", flush=True)


if __name__ == "__main__":
    main()
