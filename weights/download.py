"""Download the two EDM priors from Zenodo into weights/ and check their SHA-256.

  python weights/download.py            both priors
  python weights/download.py brain      fastMRI brain (conditional: label 0 = T2, 1 = T1, 8 = FLAIR); Table I(A), I(B)
  python weights/download.py knee       fastMRI knee (unconditional); Table I(C)
"""
import hashlib
import os
import sys

import requests

ZENODO = "https://zenodo.org/records/25103309/files/{}?download=1"  # doi:10.5281/zenodo.25103309
FILES = {
    "brain": ("fastmri_score_model.pkl", "6ef4ccf4ff8acd72421cfec06e2269810d5345c880866a8f8bd5a9152c609256"),
    "knee": ("kneemri_score_model.pkl", "7fc43ef6992ee5d62b3e6def5980bf6f1dc478c8ddc5f29d233c5001f10e5c51"),
}
HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(key):
    name, digest = FILES[key]
    path = os.path.join(HERE, name)
    if os.path.exists(path) and sha256(path) == digest:
        print(f"{name}: present")
        return
    with requests.get(ZENODO.format(name), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path + ".part", "wb") as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
    if sha256(path + ".part") != digest:
        raise RuntimeError(f"{name}: checksum mismatch")
    os.replace(path + ".part", path)
    print(f"{name}: downloaded")


if __name__ == "__main__":
    for k in sys.argv[1:] or FILES:
        fetch(k)
