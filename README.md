# D-MOD: Diffusion Mode Estimation for Accelerated MRI

Reference implementation of **D-MOD** and the baselines it is compared against.

> Md Kawsar Ahmed and Jacob Mathews, *D-MOD: Diffusion Mode Estimation for
> Accelerated MRI*, IEEE Transactions on Medical Imaging (2026).

Most diffusion-based MRI reconstruction methods are posterior *samplers*: each
run returns a random draw, so a reproducible result needs many samples averaged
together. D-MOD instead estimates a **mode** of the posterior. One deterministic
reconstruction matches or beats the 10-sample MMSE estimates of the baselines at
an order of magnitude less compute.

## Method

Each iteration is a minorize–maximize step on a lower bound of the smoothed
log-posterior, so every iteration provably increases the objective — with no
step size to tune and no Lipschitz constant to estimate.

```
x ← 0
for σ_t in σ_max … σ_min:                                   # T annealing levels
    repeat K times:                                         # minorize–maximize
        renoise    x_s ~ N(x, σ_t² I),   s = 1 … S
        denoise    x̂₀(x_s)                                  # pretrained diffusion prior
        average    x̃₀ ← (1/S) Σ_s x̂₀(x_s)                   # ∇ of the prior term
        maximize   (AᴴA/β_y² + I/σ_t²) x  =  Aᴴy/β_y² + x̃₀/σ_t²
                                                            # exact maximizer, L CG steps
return x
```

Each level is warm-started from the preceding one. Total NFE = `T · S · K`.

## Results

This repository reproduces one row of Table I: **fastMRI brain, axial T1, 1-D
Cartesian ×5, 12 ACS lines, 30 subjects.** *Sample* is a single reconstruction;
*MMSE* averages 10 independent runs.

| Method | Sample (PSNR/SSIM) | MMSE (PSNR/SSIM) |
| --- | --- | --- |
| DPS | 32.33 / 0.905 | 34.45 / 0.939 |
| DAPS | 33.24 / 0.915 | 35.70 / 0.949 |
| DDS | 33.67 / 0.932 | 35.80 / 0.949 |
| DiffPIR | 35.24 / 0.947 | 36.06 / 0.954 |
| SNORE-P | 35.52 / 0.945 | 35.82 / 0.948 |
| **D-MOD** | **36.07 / 0.952** | **36.20 / 0.952** |

A single D-MOD reconstruction takes 3.5 s per slice against 3.8–25.5 s for the
baselines, and 34.9 s against 37.8–255.2 s for the 10-sample estimates.

`results/` holds the metric files these numbers come from; the D-MOD notebook
writes its own on the first run.

## Contents

| Notebook | Method |
| --- | --- |
| `D-MOD.ipynb` | **D-MOD** (proposed) |
| `DPS.ipynb` | DPS — Diffusion Posterior Sampling |
| `DAPS.ipynb` | DAPS — Decoupled Annealing Posterior Sampling |
| `DDS.ipynb` | DDS — Decomposed Diffusion Sampling |
| `Diff-PIR.ipynb` | DiffPIR — Diffusion Plug-and-Play Image Restoration |
| `Ann-SNORE-Prox.ipynb` | SNORE-P — annealed proximal stochastic denoising regularization |

All six share the same score model, subjects, forward operator and
undersampling mask, and differ only in the sampler.

| Support code | Purpose |
| --- | --- |
| `Sense.py` | Multi-coil SENSE operator: forward `A`, adjoint `AHb`, normal `AHA`, regularised inverse `inv` (the CG solve above). |
| `cg.py` | Conjugate-gradient block. |
| `dnnlib/`, `torch_utils/` | EDM plumbing, vendored from [NVlabs/edm](https://github.com/NVlabs/edm). |
| `bart/` | BART sources, for ESPIRiT sensitivity estimation on datasets that ship raw k-space. Not used by the experiment above — run `make` inside if you need the binary. |

## Setup

```bash
conda create -n dmod python=3.12 && conda activate dmod
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

A CUDA GPU is required.

**Weights** → `model_weight/Full_fastmri_score_model.pkl`, a pickle with an
`'ema'` key holding the conditional EDM prior trained on fastMRI brain data
(labels: `0` = T2, `1` = T1, `8` = FLAIR; the notebooks select `1`).

**Data** → `data/*.pkl`, one pickle per subject holding `cropped_kspace` and
`coil_sensitivity_maps`, both `(S, C, H, W)` complex. The notebooks evaluate
**every `.pkl` in `data/`**, so the validation set is whatever you put there —
the paper uses 30 axial-T1 subjects. Undersampling is retrospective and
generated in the notebook, so nothing needs precomputing.

## Usage

Open a notebook and run top to bottom. Each one loads the prior, defines its
`sampling_step`, loops over the subjects in `data/` reconstructing every slice, writes
`results/<method>_t1_5.txt`, and renders figures for the last slice into
`images/`. Paths are set in the first cell (`DATA_DIR`, `MODEL_DIR`,
`RESULTS_DIR`, `IMAGES_DIR`).

The full loop takes hours. To reconstruct one slice and inspect the figures,
uncomment the two `# break` lines at the bottom of the loop cell.

Hyper-parameters live in the cell above the loop:

| Paper | `D-MOD.ipynb` | Default |
| --- | --- | --- |
| `T` — annealing steps | `num_steps` | 30 |
| `S` — renoised draws per prior step | `N` | 5 |
| `K` — inner MM iterations | `corr_steps` | 1 |
| `L` — CG iterations per solve | `sense(iter=…)` | 10 |
| `β_y` — measurement noise std | `eta` | 0.01 |

Two notes. `S_schedule` holds `S = 1` while `σ_t > sigma_th` and raises it to
`N` below, spending the sample budget where it pays off. And `nS` is the number
of independent runs averaged: `nS = 1` gives the *Sample* column above, `nS = 10`
the *MMSE* column.

## Acknowledgements

Score model and `dnnlib`/`torch_utils` from [NVlabs/edm](https://github.com/NVlabs/edm).
`bart/` is the [BART toolbox](https://mrirecon.github.io/bart/) under its own
licence (`bart/LICENSE`). Data from [fastMRI](https://fastmri.med.nyu.edu/).
