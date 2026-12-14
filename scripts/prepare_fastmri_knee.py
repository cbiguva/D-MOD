"""Prepare the fastMRI knee slices of Table I(C) from the raw multicoil .h5 files.

Per listed slice: the full k-space (no crop) and coil maps estimated by ESPIRiT with BART (`ecalib -m 1 -c0`: one map, no
eigenvalue crop) from that k-space. The scale is the RSS normalization of the whole volume (torch_utils.misc.rss_normalization),
so every slice of the volume is read. Output: data/fastmri_knee/<volume>.pkl.

Needs BART (https://mrirecon.github.io/bart/; the paper used v1.0.00) with its Python wrapper: pass --bart or set
BART_TOOLBOX_PATH. The volumes are in the official fastMRI knee multicoil validation set (https://fastmri.med.nyu.edu/):

  python scripts/prepare_fastmri_knee.py --raw /path/to/knee_multicoil_val --bart /path/to/bart --workers 8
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


def setup_bart(path):
    os.environ["BART_TOOLBOX_PATH"] = os.environ["TOOLBOX_PATH"] = path
    sys.path.insert(0, os.path.join(path, "python"))


def prepare(job):
    raw, target, slices, bart_path = job
    if os.path.exists(target):
        return target
    setup_bart(bart_path)
    from bart import bart
    torch.set_num_threads(2)
    with h5py.File(raw, "r") as h:
        vol = np.asarray(h["kspace"], dtype=np.complex64)  # (slices, coils, H, W)
    scale = float(rss_normalization(torch.from_numpy(vol)))
    k = vol[slices]
    m = np.stack([np.transpose(np.squeeze(bart(1, "ecalib -m 1 -c0", np.transpose(s, (1, 2, 0))[:, :, None, :])), (2, 0, 1))
                  for s in k]).astype(np.complex64)
    with open(target + ".tmp", "wb") as f:
        pickle.dump({"kspace": k, "smaps": m, "slice_index": list(slices), "scale": scale}, f, protocol=4)
    os.replace(target + ".tmp", target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the fastMRI knee multicoil validation .h5 files")
    ap.add_argument("--bart", default=os.environ.get("BART_TOOLBOX_PATH"), help="BART folder (with bart and python/)")
    ap.add_argument("--out", default=os.path.join(REPO, "data", "fastmri_knee"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not a.bart:
        sys.exit("BART not found: pass --bart or set BART_TOOLBOX_PATH")
    os.makedirs(a.out, exist_ok=True)
    items = json.load(open(os.path.join(REPO, "splits", "fastmri_knee_test.json")))["items"]
    missing = [i["file"] for i in items if not os.path.exists(os.path.join(a.raw, i["file"]))]
    if missing:
        sys.exit(f"{len(missing)} listed volumes are not in {a.raw}, e.g. {missing[:3]}")
    jobs = [(os.path.join(a.raw, i["file"]), os.path.join(a.out, i["file"][:-3] + ".pkl"), i["slices"], a.bart) for i in items]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for n, t in enumerate(ex.map(prepare, jobs), 1):
            print(f"{n}/{len(jobs)} {os.path.basename(t)}", flush=True)


if __name__ == "__main__":
    main()
