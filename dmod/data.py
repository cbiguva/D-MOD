"""Datasets of Table I: slice lists, prepared slices, priors and sampling masks.

Prepared data (scripts/prepare_*.py) are one pickle per volume in data/<dataset>/<name>.pkl holding the listed slices only:
kspace (n, C, H, W) complex64, smaps (n, C, H, W) complex64, slice_index (list), scale (float). The k-space used by the
methods is kspace / scale.
"""
import json
import os

import numpy as np
import torch

from .core import REPO, WEIGHTS, load_pickle, poisson_disk_mask_2d

DATA = os.path.join(REPO, "data")
DATASETS = {
    # name: split file, prior, settings (setting: (contrast / prior label, acceleration)), mask type, subjects
    "fastmri_brain": dict(split="fastmri_brain_test", prior="brain", mask="1d",
                          settings={f"{c}_x{a}": (c, a) for c in ("t1", "t2", "flair") for a in (5, 10)}),
    "calgary_campinas": dict(split="calgary_campinas_test", prior="brain", mask="poisson2d",
                             settings={f"cc_x{a}": ("t1", a) for a in (4, 8)}),
    "fastmri_knee": dict(split="fastmri_knee_test", prior="knee", mask="1d",
                         settings={f"knee_x{a}": ("knee", a) for a in (3, 5)}),
}


def volumes(dataset, contrast=None):
    """[(name, slices)] of the dataset's test list (fastMRI brain: of one contrast)."""
    items = json.load(open(os.path.join(REPO, "splits", DATASETS[dataset]["split"] + ".json")))["items"]
    if contrast is not None and dataset == "fastmri_brain":
        items = [i for i in items if i["contrast"] == contrast]
    return [(os.path.splitext(i["file"])[0] if i["file"].endswith(".h5") else i["file"], i["slices"]) for i in items]


def load(dataset, name, slices=None, root=DATA):
    """(k-space, coil maps, slice indices) of the prepared slices of one volume."""
    d = load_pickle(os.path.join(root, dataset, name + ".pkl"))
    have = list(d["slice_index"])
    idx = have if slices is None else list(slices)
    pos = [have.index(i) for i in idx]
    return torch.tensor(np.asarray(d["kspace"][pos])) / d["scale"], torch.tensor(np.asarray(d["smaps"][pos])), idx


def mask(dataset, acc, H, W):
    """The (H, W) sampling mask, or None for the 1D Cartesian mask that run.reconstruct builds itself."""
    return poisson_disk_mask_2d(H, W, acc) if DATASETS[dataset]["mask"] == "poisson2d" else None


def prior_path(dataset):
    return WEIGHTS[DATASETS[dataset]["prior"]]
