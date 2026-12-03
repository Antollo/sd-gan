#!/bin/bash
#SBATCH --job-name=sdgan-eval-stylenat
#SBATCH --output=eval-stylenat-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
CKPT_DIR="$ROOT_DIR/checkpoints/stylenat"
GEN_DIR="$ROOT_DIR/results/stylenat"
CALC_DATASETS="$ROOT_DIR/scripts/eval/calc_metrics_datasets.py"

mkdir -p "$GEN_DIR"

# 1. Native FID-50k + generate 5 x 50k image sets
cd "$ROOT_DIR/models/stylenat"
source .venv/bin/activate
export TORCH_CUDA_ARCH_LIST="9.0"
export LD_LIBRARY_PATH="$(echo .venv/lib/python3.12/site-packages/nvidia/*/lib | tr ' ' ':'):${LD_LIBRARY_PATH:-}"

SEED_RANGES=(
    "range(0,50000)"
    "range(50000,100000)"
    "range(100000,150000)"
    "range(150000,200000)"
    "range(200000,250000)"
)

for name in ffhq256-baseline ffhq256-sd; do
    ckpt="$CKPT_DIR/${name}.pt"
    python main.py type=evaluate +restart.ckpt="$ckpt" dataset.path="$DATA_DIR/ffhq256/" evaluation.batch=16 evaluation.num_batches=3125

    for idx in "${!SEED_RANGES[@]}"; do
        out_dir="$GEN_DIR/${name}_50k_images_$((idx + 1))"
        python main.py type=inference +inference.seeds="'${SEED_RANGES[$idx]}'" +restart.ckpt="$ckpt" inference.save_path="$out_dir"
    done
done
deactivate

# 2. Precision/Recall and 5 x rFID on the generated image sets
cd "$ROOT_DIR/models/projected-gan"
source .venv/bin/activate

for name in ffhq256-baseline ffhq256-sd; do
    PYTHONPATH=. python "$CALC_DATASETS" --data1 "$DATA_DIR/ffhq256.zip" --data2 "$GEN_DIR/${name}_50k_images_1" --metrics pr50k3_full
    for idx in 1 2 3 4 5; do
        PYTHONPATH=. python "$CALC_DATASETS" --data1 "$DATA_DIR/ffhq256.zip" --data2 "$GEN_DIR/${name}_50k_images_${idx}" --metrics rfid50k_full
    done
done
