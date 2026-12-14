"""Run the cells of Table I and summarize them as in the paper.

Results: results/<dataset>/<setting>/<method>/<volume>.csv, one row per (slice, seed) plus a seed = -1 row per slice for the
seed-averaged image; config.json next to them. An interrupted run resumes at the next volume.

Summary (Table I): slices are averaged within each volume first; values are mean +/- SD over volumes.
  Sample   PSNR / SSIM of one reconstruction (the last seed)
  AVG      PSNR / SSIM of the seed-averaged image (10 seeds)
  seed SD  SD of the per-seed PSNRs of a slice
  pix SD   pixel SD over seeds inside the support, relative to the ground-truth maximum
D-MOD is compared with every other method by a paired Wilcoxon test and a paired t-test on the volume means, Holm-corrected
within each setting.
"""
import collections
import csv
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from . import data
from .core import load_prior
from .run import BASE_SEED, FIELDS, config_id, reconstruct, rows_for

RESULTS = os.path.join(data.REPO, "results")
ORDER = ["sense", "dmod", "diffpir", "dds", "daps", "dps", "snore", "sgpnp"]
NAMES = {"sense": "SENSE", "dmod": "D-MOD", "diffpir": "DiffPIR", "dds": "DDS", "daps": "DAPS", "dps": "DPS",
         "snore": "SNORE-P", "sgpnp": "SGPnP"}


def settings(dataset):
    """{setting: {method: {"config", "n_seeds"}}} as run for the paper (configs/table1_<dataset>.json)."""
    return json.load(open(os.path.join(data.REPO, "configs", f"table1_{dataset}.json")))["settings"]


def run_cell(net, dataset, setting, method, device, out=RESULTS, volumes=None, n_seeds=None, max_batch=8, chunk=32,
             log=print):
    """One Table I cell: every test volume (or the first `volumes`) with the paper's config and seeds."""
    contrast, acc = data.DATASETS[dataset]["settings"][setting]
    cell = settings(dataset)[setting][method]
    cfg, seeds = cell["config"], [BASE_SEED + j for j in range(n_seeds or cell["n_seeds"])]
    d = os.path.join(out, dataset, setting, method)
    os.makedirs(d, exist_ok=True)
    json.dump({"method": method, "config": cfg, "config_id": config_id(method, cfg), "seeds": seeds},
              open(os.path.join(d, "config.json"), "w"), indent=1)
    vols = data.volumes(dataset, contrast)[:volumes]
    for i, (name, slices) in enumerate(vols, 1):
        target = os.path.join(d, name + ".csv")
        if os.path.exists(target):
            continue
        ksp, coils, idx = data.load(dataset, name, slices)
        m = data.mask(dataset, acc, *ksp.shape[-2:])
        recs, gts, sec = reconstruct(net, ksp, coils, contrast, acc, method, cfg, seeds, device, max_batch, chunk, mask=m)
        meta = {"contrast": contrast, "acc": acc, "method": method, "config": config_id(method, cfg), "subject": name}
        rows = rows_for(recs, gts, idx, seeds, meta, sec)
        with open(target + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(target + ".tmp", target)
        p = np.mean([r["psnr"] for r in rows if r["seed"] != -1])
        log(f"{dataset} {setting} {method} [{i}/{len(vols)}] {name}: PSNR {p:.3f} dB, {sec:.2f} s/run (batched)")
    return d


def run_table(dataset, device, methods=None, out=RESULTS, volumes=None, n_seeds=None, max_batch=8, chunk=32, log=print):
    net = load_prior(device, data.prior_path(dataset))
    for setting, cells in settings(dataset).items():
        for method in (methods or [m for m in ORDER if m in cells]):
            run_cell(net, dataset, setting, method, device, out, volumes, n_seeds, max_batch, chunk, log)


def volume_stats(rows):
    """Per-volume means of Sample, AVG, seed SD and pixel SD."""
    seeds = sorted({int(r["seed"]) for r in rows if r["seed"] != "-1"})
    last = str(seeds[-1])
    by = collections.defaultdict(list)
    for r in rows:
        if r["seed"] != "-1":
            by[r["slice"]].append(float(r["psnr"]))
    pick = lambda seed, k: np.mean([float(r[k]) for r in rows if r["seed"] == seed])
    avg = [r for r in rows if r["seed"] == "-1"]
    return {"sample_psnr": pick(last, "psnr"), "sample_ssim": pick(last, "ssim"),
            "avg_psnr": np.mean([float(r["psnr"]) for r in avg]), "avg_ssim": np.mean([float(r["ssim"]) for r in avg]),
            "seed_sd": np.mean([np.std(v, ddof=1) for v in by.values()]) if len(seeds) > 1 else 0.0,
            "pix_sd": np.mean([float(r["pix_sd_support"]) for r in avg]) if len(seeds) > 1 else 0.0,
            "sec": np.mean([float(r["sec_per_run"]) for r in avg])}


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def summarize(dirs):
    """dirs: {(setting, method): folder of per-volume CSVs}. Returns the Table I rows (one per setting and method)."""
    out = []
    for setting in dict.fromkeys(s for s, _ in dirs):
        stats = {}
        for m in ORDER:
            if (setting, m) in dirs:
                files = glob.glob(os.path.join(dirs[(setting, m)], "*.csv"))
                stats[m] = {os.path.basename(f)[:-4]: volume_stats(list(csv.DictReader(open(f)))) for f in files}
        ref, others = stats.get("dmod", {}), [m for m in stats if m != "dmod"]
        p = {}
        for key in ("sample_psnr", "avg_psnr", "pix_sd"):
            for test, suffix in ((lambda d: wilcoxon(d).pvalue, ""), (lambda d: ttest_rel(d, np.zeros(len(d))).pvalue, "_t")):
                raw = []
                for m in others:
                    common = sorted(set(ref) & set(stats[m]))
                    d = [ref[s][key] - stats[m][s][key] for s in common]
                    raw.append(test(d) if len(common) >= 6 and np.any(d) else np.nan)
                p[key + suffix] = dict(zip(others, holm(np.nan_to_num(np.array(raw), nan=1.0)) if raw else []))
        rows = []
        for m, st in stats.items():
            v = lambda k: np.array([x[k] for x in st.values()])
            row = {"setting": setting, "method": m, "n_volumes": len(st)}
            for k in ("sample_psnr", "sample_ssim", "avg_psnr", "avg_ssim", "seed_sd", "pix_sd", "sec"):
                row[k], row[k + "_sd"] = float(v(k).mean()), float(v(k).std(ddof=1)) if len(st) > 1 else 0.0
            for col, key in (("p_sample", "sample_psnr"), ("p_avg", "avg_psnr"), ("p_pix", "pix_sd")):
                row[col], row[col + "_t"] = p[key].get(m, np.nan), p[key + "_t"].get(m, np.nan)
            rows.append(row)
        dm = next((r for r in rows if r["method"] == "dmod"), None)
        base = [r for r in rows if r["method"] not in ("dmod", "sense")]
        for r in rows:
            r["pix_ratio"] = dm["pix_sd"] / r["pix_sd"] if dm and r["pix_sd"] else np.nan
            r["pix_ref"], r["p_pix_ref"], r["p_pix_ref_t"] = "", np.nan, np.nan
        if dm and base:  # D-MOD's pixel SD against the baseline with the lowest pixel SD
            b = min(base, key=lambda r: r["pix_sd"])
            dm["pix_ref"], dm["p_pix_ref"], dm["p_pix_ref_t"] = b["method"], b["p_pix"], b["p_pix_t"]
        out += rows
    return pd.DataFrame(out)


def summary(dataset, out=RESULTS):
    """Table I rows of a dataset from results/<dataset>/."""
    dirs = {(s, m): os.path.join(out, dataset, s, m) for s, cells in settings(dataset).items() for m in cells
            if glob.glob(os.path.join(out, dataset, s, m, "*.csv"))}
    return summarize(dirs)


def show(df):
    """The paper's layout: PSNR / SSIM of one sample and of the 10-seed average, D-MOD's Holm-corrected p-values."""
    t = df.assign(Method=df.method.map(NAMES),
                  Sample=df.apply(lambda r: f"{r.sample_psnr:.2f} / {r.sample_ssim:.4f}", axis=1),
                  AVG=df.apply(lambda r: f"{r.avg_psnr:.2f} / {r.avg_ssim:.4f}", axis=1),
                  **{"pix SD": df.pix_sd.map(lambda v: f"{v:.5f}"), "p Sample": df.p_sample.map(lambda v: "" if np.isnan(v) else f"{v:.1e}"),
                     "p AVG": df.p_avg.map(lambda v: "" if np.isnan(v) else f"{v:.1e}"), "s / run": df.sec.map(lambda v: f"{v:.2f}")})
    return t[["setting", "Method", "n_volumes", "Sample", "AVG", "pix SD", "p Sample", "p AVG", "s / run"]]
