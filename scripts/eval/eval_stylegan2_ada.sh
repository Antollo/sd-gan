#!/bin/bash
#SBATCH --job-name=sdgan-eval-stylegan2
#SBATCH --output=eval-stylegan2-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
CKPT_DIR="$ROOT_DIR/checkpoints/stylegan2-ada"

cd "$ROOT_DIR/models/stylegan2-ada-pytorch"
source .venv/bin/activate

eval_model() {
    local ckpt="$1"
    local data="$2"
    python calc_metrics.py --metrics=fid50k_full,pr50k3_full --data="$data" --network="$ckpt"
    for i in 1 2 3 4 5; do
        python calc_metrics.py --metrics=rfid50k_full --data="$data" --network="$ckpt"
    done
}

# FFHQ 256x256
eval_model "$CKPT_DIR/ffhq256-baseline.pkl" "$DATA_DIR/ffhq256.zip"
eval_model "$CKPT_DIR/ffhq256-sd.pkl"       "$DATA_DIR/ffhq256.zip"
eval_model "$CKPT_DIR/ffhq256-sd-l1.pkl"    "$DATA_DIR/ffhq256.zip"

# LSUN Church 256x256
eval_model "$CKPT_DIR/church256-baseline.pkl" "$DATA_DIR/church256.zip"
eval_model "$CKPT_DIR/church256-sd.pkl"       "$DATA_DIR/church256.zip"
eval_model "$CKPT_DIR/church256-sd-l1.pkl"    "$DATA_DIR/church256.zip"
