#!/bin/bash
#SBATCH --job-name=sdgan-eval-stylegan-xl
#SBATCH --output=eval-stylegan-xl-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
CKPT_DIR="$ROOT_DIR/checkpoints/stylegan-xl"

cd "$ROOT_DIR/models/stylegan-xl"
source .venv/bin/activate
export TORCH_EXTENSIONS_DIR="./.torch_extensions"

eval_model() {
    local ckpt="$1"
    python calc_metrics.py --metrics=fid50k_full,pr50k3_full --data="$DATA_DIR/imagenet64.zip" --network="$ckpt"
    for i in 1 2 3 4 5; do
        python calc_metrics.py --metrics=rfid50k_full --data="$DATA_DIR/imagenet64.zip" --network="$ckpt"
    done
}

# ImageNet 64x64
eval_model "$CKPT_DIR/imagenet64-baseline.pkl"
eval_model "$CKPT_DIR/imagenet64-sd.pkl"
eval_model "$CKPT_DIR/imagenet64-sd-ramp.pkl"
