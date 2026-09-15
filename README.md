# D-MOD

Reference implementation of **D-MOD**, a diffusion-prior sampler for accelerated
multi-coil MRI reconstruction, together with the baselines it is compared
against.

This repository reproduces a single experiment: **fastMRI brain, axial T1,
1-D Gaussian undersampling at acceleration ×5 with 12 ACS lines.** Every
notebook loads the same EDM score model, the same 30-subject validation list and
the same forward operator, and differs only in the posterior sampler.

---

## Contents

| File | What it runs |
| --- | --- |
| `D-MOD_t1.ipynb` | **D-MOD** (proposed) |
| `DPS_t1.ipynb` | DPS — Diffusion Posterior Sampling |
| `DDS_t1.ipynb` | DDS — Decomposed Diffusion Sampling |
| `DAPS_t1.ipynb` | DAPS — Decoupled Annealing Posterior Sampling |
| `Diff-PIR_t1.ipynb` | Diff-PIR — Diffusion Plug-and-Play Image Restoration |
| `Ann-SNORE-Prox_t1.ipynb` | Annealed SNORE with a proximal step |

Supporting code:

| File / directory | Purpose |
| --- | --- |
| `Sense.py` | Multi-coil SENSE forward operator `A`, its adjoint `AHb`, the normal operator `AHA`, a regularised inverse `inv`, and the preconditioned-noise operator `PCnoise`. Works on `(B, C, H, W)` tensors. |
| `Sense1.py` | Same operator for `(B, 1, C, H, W)` tensors (whole-volume batching). |
| `cg.py` | Conjugate-gradient block used by `Sense.inv`. |
| `dnnlib/`, `torch_utils/` | EDM plumbing (pickle persistence, `open_url`, `rss_normalization`). Vendored from [NVlabs/edm](https://github.com/NVlabs/edm). |
| `bart/` | BART toolbox sources, used for ESPIRiT coil-sensitivity estimation on datasets that ship raw k-space without sensitivity maps. Not needed for the fastMRI experiment below. |
| `val30_t1.pkl` | The 30 axial-T1 subject files used for validation (stored as file names). |
| `results/` | Metric summaries. The checked-in `*_t1_5.txt` files are the reference numbers for this experiment. |

Empty by design, populated by you:

- `model_weight/` — the score-model checkpoint.
- `data/` — the pre-processed fastMRI subjects.
- `images/` — figures written by the notebooks.

---

## Setup

```bash
conda create -n dmod python=3.12
conda activate dmod

# install PyTorch for your CUDA version first
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

A CUDA GPU is required — the samplers and the SENSE operator both call
`torch.device('cuda')` unconditionally.

### Model weights

Place the EDM checkpoint here:

```
model_weight/Full_fastmri_score_model.pkl
```

It is a pickle containing an `'ema'` key holding the score network, trained on
fastMRI brain data with three class labels (`0` = T2, `1` = T1, `8` = FLAIR).
The notebooks select label `1`.

### Data

Place the pre-processed fastMRI subject files here:

```
data/file_brain_AXT1_<...>.pkl
```

One pickle per subject, holding a dict with two keys:

| Key | Shape | Meaning |
| --- | --- | --- |
| `cropped_kspace` | `(S, C, H, W)` complex | centre-cropped, fully sampled multi-coil k-space |
| `coil_sensitivity_maps` | `(S, C, H, W)` complex | per-slice coil sensitivities |

`val30_t1.pkl` stores the validation subjects as absolute paths from the
original cluster; the notebooks take only the base name and look the file up
under `data/`, so only the file names have to match.

The retrospective undersampling mask is generated inside the notebooks by
`gaussian_sampling_mask_1d(shape, acc=5, acs=12)` — nothing needs to be
precomputed.

### BART (optional)

`bart/` ships sources only. If you need the binary:

```bash
cd bart && make
```

Then point the notebooks at it with `BART_TOOLBOX_PATH`. The fastMRI experiment
in this repository never calls BART, because the pre-processed subjects already
carry coil sensitivity maps.

---

## Running an experiment

Open any notebook and run the cells top to bottom. Each one:

1. imports the shared helpers and defines `DATA_DIR` / `MODEL_DIR` /
   `RESULTS_DIR` / `IMAGES_DIR` — change these here if your files live
   elsewhere;
2. loads the score model;
3. defines that method's `sampling_step`;
4. sets the sampler hyper-parameters, including `acc=5` and `acs=12`;
5. loops over the validation subjects, reconstructing every slice and
   accumulating PSNR/SSIM against the coil-combined reconstruction from the
   fully sampled k-space, with a regularised SENSE reconstruction of the
   undersampled data as the classical reference;
6. writes a summary to `results/<method>_t1_5.txt`;
7. renders the figures for the last reconstructed slice into `images/`.

The validation loop is slow — a few tens of seconds per slice per method on one
GPU, times 28–30 subjects. To reconstruct a single slice for a quick look at the
figures, uncomment the two `# break` lines at the bottom of the loop cell.

### Reported numbers

`results/*_t1_5.txt` holds the reference metrics, averaged over the validation
set, at ×5:

| Method | PSNR (MMSE) | PSNR (sample) | SSIM (MMSE) | SSIM (sample) |
| --- | --- | --- | --- | --- |
| DPS | 34.452 dB | 32.331 dB | 0.939 | 0.905 |
| DDS | 35.803 dB | 33.668 dB | 0.949 | 0.932 |
| DAPS | 35.701 dB | 33.243 dB | 0.949 | 0.915 |
| Diff-PIR | 36.055 dB | 35.236 dB | 0.954 | 0.947 |
| Ann-SNORE-Prox | 35.818 dB | 35.522 dB | 0.948 | 0.945 |

SENSE, the classical baseline all methods are measured against, reaches
32.5 dB / 0.910.

The *MMSE* column averages `nS` posterior samples; the *sample* column reports a
single posterior draw. The baselines use `nS = 10`. `D-MOD_t1.ipynb` currently
ships with `nS = 1`, which makes its two columns identical — raise it to 10 to
match the baselines.

---

## Acknowledgements

The EDM score model and the `dnnlib` / `torch_utils` packages come from
[NVlabs/edm](https://github.com/NVlabs/edm). `bart/` is the
[BART toolbox](https://mrirecon.github.io/bart/) and keeps its own licence
(`bart/LICENSE`). The data is the [fastMRI](https://fastmri.med.nyu.edu/) brain
dataset.
