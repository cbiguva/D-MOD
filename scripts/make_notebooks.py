"""Writes notebooks/table1_*.ipynb (one per dataset of Table I). Rerun after editing the cells below."""
import os

import nbformat as nbf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    "fastmri_brain": dict(title="Table I(A): fastMRI brain", prep="prepare_fastmri_brain.py --raw <folder of .h5> --split test",
                          what="T1, T2 and FLAIR, 1D Cartesian mask with 12 ACS lines, x5 and x10; 30 test volumes per "
                               "contrast (every slice but the two outermost at each end); the conditional brain prior."),
    "calgary_campinas": dict(title="Table I(B): Calgary-Campinas", prep="prepare_calgary.py --raw <folder of .h5>",
                             what="12-channel T1 brain, 2D Poisson-disk mask with a 12 x 12 calibration region, x4 and x8; "
                                  "20 volumes x 10 slices; the fastMRI brain prior (T1 label), no retuning."),
    "fastmri_knee": dict(title="Table I(C): fastMRI knee", prep="prepare_fastmri_knee.py --raw <folder of .h5>",
                         what="1D Cartesian mask with 12 ACS lines, x3 and x5; 20 volumes x 10 slices; the unconditional "
                              "knee prior, no retuning."),
}


def notebook(ds, d):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(f"# {d['title']}\n\nReproduces {d['title'].split(':')[0]} of the paper: {d['what']}\n\n"
           "Every method runs with the setting of the paper (`configs/table1_" + ds + ".json`: tuned on the fastMRI "
           "brain validation slices, with the measured noise level of the dataset) and the paper's seeds, 10 runs per slice "
           "(SENSE: 1).\n\n**Before running:** the prior weights in `weights/` (`python weights/download.py`) and the "
           f"prepared slices in `data/{ds}/` (`python scripts/{d['prep']}`)."),
        code("import os, sys\nsys.path.insert(0, os.path.abspath('..'))\n\nimport pandas as pd\nimport torch\n\n"
             "from methods import table\n\nDATASET = '" + ds + "'\ndevice = torch.device('cuda:0')"),
        md("## Settings\n\nThe configuration of every method, as passed to `methods/methods.py` (one row per setting and method)."),
        code("cfg = table.settings(DATASET)\n"
             "pd.DataFrame([{'setting': s, 'method': table.NAMES[m], 'seeds': v['n_seeds'], **v['config']}\n"
             "              for s, cells in cfg.items() for m, v in cells.items()]).fillna('')"),
        md("## Run\n\n`QUICK = True` runs 2 volumes with 2 seeds per cell (minutes) to check the setup; `QUICK = False` runs "
           "the full table (many GPU hours: every method, every setting, 10 seeds). Results go to "
           f"`results/{ds}/<setting>/<method>/<volume>.csv`; an interrupted run resumes at the next volume. To run a subset, "
           "pass `methods=['dmod', 'diffpir']`. Lower `max_batch` if the GPU runs out of memory."),
        code("QUICK = True\n\nout = os.path.abspath('../results' + ('_quick' if QUICK else ''))\n"
             "table.run_table(DATASET, device, out=out, volumes=2 if QUICK else None, n_seeds=2 if QUICK else None,\n"
             "                max_batch=8)"),
        md("## Table\n\nPer method and setting: PSNR / SSIM of one reconstruction (*Sample*) and of the 10-run average (*AVG*), "
           "pixel SD over the runs, and D-MOD against each method: Holm-corrected paired Wilcoxon p-values on the volume means. "
           "`df` holds every column (SDs over volumes, paired t-tests, runtimes)."),
        code("df = table.summary(DATASET, out=out)\ntable.show(df)"),
        md("## Compared with the paper\n\nDifferences from the paper's values (`paper_results/`). With the full run they are "
           "at GPU rounding level; the quick run uses 2 volumes and 2 seeds, so it is only a rough check."),
        code("paper = pd.read_csv(f'../paper_results/table1_{DATASET}.csv')\n"
             "cmp = df.merge(paper, on=['setting', 'method'], suffixes=('', '_paper'))\n"
             "for k in ('sample_psnr', 'avg_psnr', 'sample_ssim', 'avg_ssim'):\n"
             "    cmp['d_' + k] = cmp[k] - cmp[k + '_paper']\n"
             "cmp[['setting', 'method', 'n_volumes', 'sample_psnr', 'sample_psnr_paper', 'd_sample_psnr', 'avg_psnr',\n"
             "     'avg_psnr_paper', 'd_avg_psnr', 'd_sample_ssim', 'd_avg_ssim']].round(3)"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    os.makedirs(os.path.join(REPO, "notebooks"), exist_ok=True)
    for ds, d in DATASETS.items():
        p = os.path.join(REPO, "notebooks", f"table1_{ds}.ipynb")
        nbf.write(notebook(ds, d), p)
        print(p)
