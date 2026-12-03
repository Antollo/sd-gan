# Evaluation & Reproducibility Guide

This folder contains the scripts to reproduce the evaluation metrics (FID, rFID, Precision, Recall) from Table 1 of the paper across all four GAN codebases.

## 1. Environment Setup

Each model lives in `models/` as a Git submodule with its own `pyproject.toml` and `uv.lock`. Install [`uv`](https://docs.astral.sh/uv/) and sync the environments you want to run:

```bash
cd models/stylegan2-ada-pytorch && uv sync && cd ../..

cd models/projected-gan && uv sync && cd ../..

cd models/stylenat && uv sync && cd ../..

cd models/stylegan-xl && uv sync && cd ../..
```

Notes:
- **StyleNAT** loads `libcusparselt` from `.venv` and compiles CUDA extensions for your GPU architecture (`TORCH_CUDA_ARCH_LIST="9.0"` for H100; adjust if using another GPU).
- **StyleGAN-XL** caches custom CUDA extensions in `TORCH_EXTENSIONS_DIR` (set to `./.torch_extensions` in the eval script).

---

## 2. Checkpoints (Hugging Face Hub)

Each architecture has its own Hugging Face model repository so you only need to download the weights you want to evaluate.

### Downloading checkpoints

Install the CLI (`pip install -U huggingface_hub`) and download any (or all) of the model repos into `checkpoints/`:

```bash
hf download Antollo/sd-gan-stylegan2-ada --local-dir checkpoints/stylegan2-ada
hf download Antollo/sd-gan-projected-gan --local-dir checkpoints/projected-gan
hf download Antollo/sd-gan-stylenat      --local-dir checkpoints/stylenat
hf download Antollo/sd-gan-stylegan-xl   --local-dir checkpoints/stylegan-xl
```

This populates:
- `checkpoints/stylegan2-ada/`: `ffhq256-{baseline,sd,sd-l1}.pkl`, `church256-{baseline,sd,sd-l1}.pkl`
- `checkpoints/projected-gan/`: `ffhq256-{baseline,sd,sd-l1}.pkl`, `church256-{baseline,sd,sd-l1}.pkl`
- `checkpoints/stylenat/`: `ffhq256-{baseline,sd}.pt`
- `checkpoints/stylegan-xl/`: `imagenet64-{baseline,sd,sd-ramp}.pkl`

---

## 3. Datasets

Place (or symlink) the benchmark datasets in `data/` at the repo root (or point `DATA_DIR` to an existing directory, e.g. `export DATA_DIR=~/data`):

- `ffhq256.zip` — FFHQ $256^2$ archive (used by StyleGAN2-ADA, ProjectedGAN, and StyleNAT's rFID/P&R)
- `ffhq256/` — extracted FFHQ $256^2$ image folder (used by StyleNAT's native FID evaluation)
- `church256.zip` — LSUN Church $256^2$ archive
- `imagenet64.zip` — ImageNet $64^2$ archive

---

## 4. Running the Evaluations

Every script computes `fid50k_full`, `pr50k3_full` (Precision & Recall), and 5 independent runs of `rfid50k_full` (since random-projection FID varies across runs; Table 1 reports mean $\pm$ std).

### Direct execution (single GPU node)

Run from the repository root (`sd-gan/`):

```bash
# Override DATA_DIR if your datasets live elsewhere (defaults to ./data)
export DATA_DIR=/path/to/data

bash scripts/eval/eval_stylegan2_ada.sh
bash scripts/eval/eval_projected_gan.sh
bash scripts/eval/eval_stylenat.sh
bash scripts/eval/eval_stylegan_xl.sh
```

### SLURM cluster

Each script includes `#SBATCH` headers (1× GPU, 4 CPUs, 64 GB RAM). Submit from the repository root:

```bash
export DATA_DIR=/path/to/data

# Submit individual jobs
sbatch --export=ALL scripts/eval/eval_stylegan2_ada.sh
sbatch --export=ALL scripts/eval/eval_projected_gan.sh
sbatch --export=ALL scripts/eval/eval_stylenat.sh
sbatch --export=ALL scripts/eval/eval_stylegan_xl.sh
```

### Note on StyleNAT evaluation

StyleNAT's native `main.py type=evaluate` computes FID-50k directly, while rFID and Precision/Recall are computed by generating 5× 50k PNG batches (`main.py type=inference` with seed ranges `0..50000` through `200000..250000`) and evaluating them against `ffhq256.zip` using `scripts/eval/calc_metrics_datasets.py` inside the `projected-gan` environment. `eval_stylenat.sh` automates both steps.
