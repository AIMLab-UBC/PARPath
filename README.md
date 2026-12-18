# PARPath

**Deep learning-based analysis of routine histopathology slides predicts response to PARP inhibitors in high-grade serous ovarian cancer**

This repository contains the training and inference code for **PARPath**, a
model that predicts response to PARP inhibitors from routine
hematoxylin-and-eosin (H&E) histopathology slides.

---

## Contents

- [License](#license)
- [Citation](#citation)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Preprocessing](#preprocessing)
- [Graph generation](#graph-generation)
- [Training](#training)
- [Inference](#inference)
- [Configuration](#configuration)
- [Acknowledgements](#acknowledgements)

---

## License

This code is released under the **PolyForm Noncommercial License 1.0.0**.

See [`LICENSE`](LICENSE) for the full text, or
<https://polyformproject.org/licenses/noncommercial/1.0.0>.

In short: you may use, modify, and redistribute this software for
noncommercial and personal purposes, including research, study, and teaching.
Commercial use is not permitted without a separate agreement.

This software builds on the open-source projects acknowledged below.

---

## Citation

If you use this code or model in your research, please cite the associated
publication:

> Nakhli, R., Rhind, M., Leung, E. et al. Deep learning-based analysis of routine histopathology slides predicts response to PARP inhibitors in high grade serous ovarian cancer. Nat Commun 17, 11714 (2026). https://doi.org/10.1038/s41467-026-79239-5

---

## Repository structure

| File | Purpose |
| --- | --- |
| `graph_generation.py` / `graph_generation.sh` | Builds nuclei graphs from patches + segmentation masks |
| `multi_modal_train.py` / `multi_modal_trainer.py` | Training entry point and trainer |
| `run_train.sh` | Launches a single training run (one fold × one seed) |
| `run_pretrained_model.py` / `run_infrence.sh` | Inference entry point and batch launcher |
| `data_workflow/` | Graph construction pipeline and cohort/fold definitions |
| `dataset/` | Dataset and dataloader implementations |
| `models/` | Network architectures (GNN, combinators, pooling, attention) |
| `utils/` | Distributed, GPU, graph and monitoring helpers |

---

## Installation

Tested on **Python 3.9–3.11**. Python 3.8 is not supported by the pinned
versions of NumPy.

Two dependencies are **not available from PyPI** and must be installed
separately.

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
```

**1. PyTorch** — select the wheel index matching your CUDA toolkit (cu118
shown; adjust as needed):

```bash
pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu118
```

**2. Remaining Python packages:**

```bash
pip install -r requirements.txt
```

**3. DGL** — not published on PyPI. Install from DGL's own wheel index:

```bash
pip install dgl==2.4.0+cu124 \
    -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
```

**4. histocartography** — its declared dependency on `dgl==0.4.3.post2`
conflicts with the DGL version above, so it must be installed without
dependency resolution:

```bash
pip install histocartography==0.2.1 --no-deps
```

> Expect installation to take up to an hour, largely due to PyTorch and DGL.

---

## Preprocessing

Whole-slide images must first be split into **4096×4096 patches at 40×
magnification**, with one zip archive per slide placed in a `patches/`
directory.

The corresponding instance segmentation masks should be generated using
**HoverNet** and stored as one HDF5 (`.h5`) file per slide in a `hovernet/`
directory.

Both directories must sit inside a parent `data` directory, one subdirectory
per slide:

```
data/
└── <slide_id>/
    ├── patches/
    │   └── <slide_id>.zip
    └── hovernet/
        └── <slide_id>.h5
```

---

## Graph generation

```bash
bash graph_generation.sh
```

Set `ROOT` at the top of the script to the directory described above. The
script submits a SLURM job by default; set `LOCAL=1` to run it in the
foreground, and adjust `SBATCH_PARTITION` / `SBATCH_MEM` to match your
cluster.

**Requirements:** 1 GPU with **30 GB VRAM** and **60 GB CPU memory**.
Graph generation can take **several days**, depending on the number of
patches and slides.

The expected output is a `graph` directory containing one graph file per
slide, written alongside the input `data` directory.

---

## Training

```bash
bash run_train.sh
```

Training was performed as **5 folds × 5 seeds = 25 separate runs**. To
reproduce, vary the flags in `run_train.sh` for each combination of
`--fold_number` (0–4) and `--seed` (0–4).

**Requirements:** 1 GPU with **50 GB VRAM** and **100 GB CPU memory**.
Each run takes approximately **2–3 days**.

The expected output of each run is a `model.pth` checkpoint.

---

## Inference

```bash
bash run_infrence.sh
```

This submits the **25 jobs** (5 folds × 5 seeds) through SLURM. Set
`LOCAL=1` to run them in the foreground instead.

> The script is named `run_infrence.sh` (sic) in this repository; the
> original filename has been retained to match the published analysis.

**Requirements:** 1 GPU with **50 GB VRAM** and **60 GB CPU memory**.
Inference takes up to **3 hours**.

Each job produces a CSV file containing the predicted risk score per patient.

> Note: `DEVICE` defaults to `cpu` in this script, matching the original
> configuration. The published results used a GPU — set `DEVICE=cuda`.

---

## Configuration

Paths are declared as environment variables at the top of each shell script,
so they can be overridden without editing:

| Variable | Used by | Purpose |
| --- | --- | --- |
| `DATA_DIR` | training | Graph files for the training cohort |
| `DATASET_SAVE_DIR` | training | Dataset cache directory |
| `SAVE_DIR` | training | Checkpoint output directory |
| `SAVED_PATH_ROOT` | inference | Root directory of trained checkpoints |
| `DATA_DIR` | inference | Graphs for the cohort being scored |
| `ROOT` | graph generation | Parent `data` directory |
| `CPUS` | graph generation | Worker/tasks count |

**Experiment tracking is disabled by default** (`--wandb false`,
`--neptune false`). To enable Weights & Biases, export your own credentials —
never commit them:

```bash
export WANDB_API_KEY=<your-key>
export WANDB_ENTITY=<your-username-or-team>
```

TCGA-derived normalisation arrays, if needed, are loaded from the paths given
by `TCGA_GBM_NORMALIZATION_PATH` / `TCGA_LGG_NORMALIZATION_PATH`.

---

## Acknowledgements

This work builds on the following open-source projects:

- [DGL](https://www.dgl.ai/) — graph learning library (Apache-2.0)
- [histocartography](https://github.com/histocartography/histocartography) —
  cell graph construction for histopathology
- [lifelines](https://github.com/CamDavidsonPilon/lifelines) — survival
  analysis utilities
- [PyTorch](https://pytorch.org/) — deep learning framework
