# D-MOD: Diffusion Mode Estimation for Accelerated MRI

Code for **D-MOD** and our implementations of the seven methods it is compared with, the prior weights, the tuned
settings, and the slice lists of every experiment. The notebooks reproduce Table I of the paper.

> Md Kawsar Ahmed and Mathews Jacob, *D-MOD: Diffusion mode estimation for accelerated MRI*,
> [arXiv:2610.40110](https://arxiv.org/abs/2610.40110) (2026).

Most diffusion-based MRI reconstruction methods are posterior *samplers*: each run returns a random draw, so a reproducible
result needs many samples averaged together, at high cost. D-MOD instead estimates a **mode** of the posterior. Each
iteration draws `S` noisy samples of the current estimate, denoises them with a standard pretrained diffusion model, and
combines their average with the measured k-space by a conjugate-gradient (CG) solve; the noise level is annealed on a fixed
schedule. These steps are exactly a minorize-maximize iteration on a lower bound of the smoothed log-posterior, so every
iteration increases the objective, with no step size or Lipschitz constant to set. Averaging the `S` denoised estimates
reduces the Monte Carlo error of each update, and with it the run-to-run variance.

On fastMRI brain (T1, T2, FLAIR), Calgary-Campinas and fastMRI knee, a single D-MOD run matches or exceeds the single-run
accuracy of every baseline (DPS, DAPS, DDS, DiffPIR, SNORE-P, SGPnP), by up to 0.6 dB, and comes within 0.13-0.72 dB of
the best baseline's ten-run average at 13-22x lower cost.

![D-MOD schematic](assets/schematic.png)

**D-MOD overview.** Starting from $`x^{(0)} = 0`$, at each noise level $`\sigma_t`$ the algorithm (i) renoises the current
estimate $`x_k`$ into samples $`x_{t,s}`$; (ii) denoises each sample with the diffusion model, $`\hat{x}_0(x_{t,s})`$ (×S);
(iii) averages the denoised estimates to obtain $`\tilde{x}_0`$; and (iv) maximizes the surrogate by $`L`$ CG steps on the
quadratic data-consistency system, giving $`x^{(n)}_{k+1}`$. The orange loop repeats these steps $`K`$ times at one noise
level (×K). The annealing arrow then moves to the next, lower level, warm-started from the current output,
$`x^{(n)}_K \rightarrow x^{(n+1)}`$; the noise scale is annealed from $`\sigma_{\max}`$ to $`\sigma_{\min}`$ over $`T`$ levels (total
NFE $`= K \sum_t S_t`$). The image panels show $`x_{t,s}`$, $`\hat{x}_0(x_{t,s})`$, $`\tilde{x}_0`$ and $`x^{(n)}_{k+1}`$ at
selected levels, each repeated $`K`$ times (×K).

## Contents

| Path | |
| --- | --- |
| `methods/methods.py` | D-MOD and the baselines: DiffPIR, DDS, DAPS, DPS, SNORE-P (annealed SNORE-Prox), SGPnP, and regularized SENSE |
| `methods/core.py` | SENSE operator and CG solver, sampling masks, EDM denoiser wrapper, per-run noise streams, PSNR / SSIM |
| `methods/run.py` | Reconstruct a set of slices with one method and score every run |
| `methods/table.py`, `methods/data.py` | Table I: datasets, runs, summary statistics (Holm-corrected Wilcoxon and paired t-tests) |
| `configs/` | The setting of every method in every Table I cell, exactly as run; the measured noise levels |
| `splits/` | Test slice lists (fastMRI brain, fastMRI knee, Calgary-Campinas) and the brain validation (tuning) slices |
| `notebooks/` | `table1_fastmri_brain.ipynb`, `table1_calgary_campinas.ipynb`, `table1_fastmri_knee.ipynb` |
| `scripts/` | Data preparation from the raw downloads |
| `paper_results/` | The paper's Table I values, for comparison |
| `weights/` | `download.py` fetches the priors from Zenodo (doi:10.5281/zenodo.25103309) |
| `third_party/edm/` | `dnnlib`, `torch_utils` from [NVlabs/edm](https://github.com/NVlabs/edm), needed to load the priors |

## Setup

```bash
conda create -n dmod python=3.12 && conda activate dmod
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python weights/download.py
```

A CUDA GPU is required. The two priors are on Zenodo, [doi:10.5281/zenodo.25103309](https://doi.org/10.5281/zenodo.25103309); `download.py` checks their SHA-256. They are EDM networks (`'ema'` key of the pickle):

| File | Prior | Used for |
| --- | --- | --- |
| `fastmri_score_model.pkl` | fastMRI brain, class-conditional (label 0 = T2, 1 = T1, 8 = FLAIR) | Table I(A), and I(B) with the T1 label |
| `kneemri_score_model.pkl` | fastMRI knee, unconditional | Table I(C) |

## Data

The datasets cannot be redistributed. Download them from the official sources and prepare the listed slices:

| Dataset | Source | Volumes used | Preparation |
| --- | --- | --- | --- |
| fastMRI brain | [fastmri.med.nyu.edu](https://fastmri.med.nyu.edu/), multicoil validation | `splits/fastmri_brain_test.json` (archive batch of each file listed) | `python scripts/prepare_fastmri_brain.py --raw <folder> --split test` |
| fastMRI knee | [fastmri.med.nyu.edu](https://fastmri.med.nyu.edu/), multicoil validation | `splits/fastmri_knee_test.json` | `python scripts/prepare_fastmri_knee.py --raw <folder> --bart <bart>` |
| Calgary-Campinas | [Calgary-Campinas public brain MR dataset](https://sites.google.com/view/calgary-campinas-dataset/home), 12-channel train/validation | `splits/calgary_campinas_test.json` | `python scripts/prepare_calgary.py --raw <folder> --bart <bart>` |

The preparation keeps only the listed slices and estimates the coil maps by ESPIRiT: sigpy `EspiritCalib` for fastMRI brain,
[BART](https://mrirecon.github.io/bart/) `ecalib` for knee (2D, per slice) and Calgary-Campinas (3D, per volume). The paper
used BART v1.0.00; `<bart>` is the BART folder (with the `bart` binary and `python/`), or set `BART_TOOLBOX_PATH`. Prepared
slices go to `data/<dataset>/<volume>.pkl`. The tuning slices of the fastMRI brain validation set are prepared with
`--split validation`.

## Reproducing Table I

Open a notebook in `notebooks/` and run it top to bottom. `QUICK = True` (the default) runs 2 volumes with 2 seeds per cell
to check the setup; `QUICK = False` runs the full table: every method, every setting, 10 seeds per slice (SENSE: 1). The last
cells print the table in the paper's layout and the difference from `paper_results/`.

From Python:

```python
import torch
from methods import table

table.run_table("fastmri_brain", torch.device("cuda:0"), methods=["dmod", "diffpir"])
table.show(table.summary("fastmri_brain"))
```

The seeds of the paper are fixed (`methods.run.BASE_SEED`, one noise stream per run), so a run does not depend on the batch
size; results agree with the paper up to GPU floating-point differences. Every method reproduces our stored runs on the
first test slice of each dataset to within 0.005 dB per run (`dev/check_reproduction.csv`). DPS backpropagates through the
network at every step, which can amplify these differences on an occasional slice; the table means are unaffected.

## Using D-MOD on other data

```python
import torch
from methods import Ctx, load_prior, WEIGHTS, dmod
from methods.core import Denoiser, Sense, make_generators

net = load_prior(device, WEIGHTS["brain"])
op = Sense(coils, mask)                        # coils (B, C, H, W), mask broadcastable to it
ctx = Ctx(op, op.adjoint(kspace * mask), kspace * mask, Denoiser(net, "t1"), make_generators(seeds, device), H, W, device)
x = dmod(ctx, T=30, S=5, K=1, L=3, sigma_max=1.0, sigma_min=0.02, sigma_th=0.06, eta=beta)   # beta: k-space noise SD
```

| Paper | Argument | Table I |
| --- | --- | --- |
| `T`, noise levels | `T`, `sigma_max`, `sigma_min` (EDM schedule, rho 7) | 30, 1.0, 0.02 |
| `S`, denoiser draws per level | `S`, at levels with sigma <= `sigma_th` (1 above) | 5, 0.06 |
| `K`, MM iterations per level | `K` | 1 |
| `L`, CG iterations per data step | `L` | 3 |
| `beta`, measurement noise SD | `eta` | measured (`configs/noise_levels.json`) |

## Citation

```bibtex
@misc{ahmed2026dmod,
  title         = {{D-MOD}: Diffusion mode estimation for accelerated {MRI}},
  author        = {Ahmed, Md Kawsar and Jacob, Mathews},
  year          = {2026},
  eprint        = {2610.40110},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.40110}
}
```

## License

[CC BY-NC-SA 4.0](LICENSE), as the EDM code it builds on; the prior weights are released under the same license.
