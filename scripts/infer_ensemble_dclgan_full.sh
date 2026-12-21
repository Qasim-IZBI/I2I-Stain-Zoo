#!/bin/bash
#SBATCH --job-name=i2i_ens_dcl_full_infer
#SBATCH --output=logs_ensemble_grid/dclgan_full_infer_%A_%a.out
#SBATCH --error=logs_ensemble_grid/dclgan_full_infer_%A_%a.err

#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=paula
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --array=0-9   # 10 jobs = 1 training set x S=10 seeds

# A→B inference for the full-data DCLGAN baseline ensemble.
#
# Array layout matches train_ensemble_dclgan_full.sh exactly:
#   tasks 0–9  ->  folders 001–035   members 01–10
#
# Same test set and settings as infer_ensemble_cyclegan_{grid,full}.sh — change TEST_A
# and DATA_RANGE in all of them, or the baseline is evaluated on different slides.
#
# Output: {subset}/model_small/inference/model_{NN}/   translated tiles
#
# No --save_aleatoric. The decomposition identity has no aleatoric term, and the
# vanilla generator has no GGD heads to produce one; inference.py would refuse a
# non-UGAC checkpoint anyway.
#
# Submit from the parent directory of the repository:
#   sbatch I2I-Stain-Zoo/scripts/infer_ensemble_dclgan_full.sh

set -eo pipefail

module purge
module load Anaconda3/2025.06-1

eval "$(conda shell.bash hook)"
set +u
conda activate i2istain
set -u

echo "Host: $(hostname)"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

mkdir -p logs_ensemble_grid

# -----------------------------
# One training set x S=10 seeds
# -----------------------------
MEMBER_ID=${SLURM_ARRAY_TASK_ID}               # 0 … 9
RANGE_TAG=data_001_035

MEMBER=$(printf "%02d" $((MEMBER_ID + 1)))   # 01 … 10

PROJECT_ROOT=I2I-Stain-Zoo

# NOTE: repoint TEST_A at the 20-case held-out cohort (liver) or the 20-case
# kidney cohort, and set DATA_RANGE to that cohort's folder count, before the
# evaluation runs. The path below is the 5-WSI BMVC test set.
TEST_A="/work2/bz66izin-VSproject/VS_Data/eval_imgs/no_overlap/testA/tiles/testA"
DATA_RANGE="1,5"

STEPS=500000    # matches train_ensemble_dclgan_full.sh

ENSEMBLE_ROOT=/work2/bz66izin-VSproject/ensemble_grid/dclgan/${RANGE_TAG}/model_small
CKPT="${ENSEMBLE_ROOT}/models/model_${MEMBER}/checkpoints/step_${STEPS}.pt"
OUTDIR="${ENSEMBLE_ROOT}/inference/model_${MEMBER}"

echo "TASK_ID=${SLURM_ARRAY_TASK_ID}  DATA=${RANGE_TAG}  MEMBER=${MEMBER}"
echo "Checkpoint : ${CKPT}"
echo "Output     : ${OUTDIR}"

# -----------------------------
# Pre-flight
# -----------------------------
if [ ! -f "${CKPT}" ]; then
    echo "[ERROR] Checkpoint not found: ${CKPT}"
    echo "        Run train_ensemble_dclgan_full.sh first (same array index)."
    exit 1
fi

if [ ! -d "${TEST_A}" ]; then
    echo "[ERROR] Test tiles not found: ${TEST_A}"
    exit 1
fi

if [ -d "${OUTDIR}" ] && [ -n "$(ls -A "${OUTDIR}" 2>/dev/null)" ]; then
    echo "[SKIP] Output directory already populated: ${OUTDIR}"
    exit 0
fi

mkdir -p "${OUTDIR}"

run_cmd() {
    echo "Running command:"
    printf ' %q' "$@"
    echo
    "$@"
}

run_cmd python "${PROJECT_ROOT}/inference.py" \
    --model      dclgan \
    --direction  A2B \
    --data       "${TEST_A}" \
    --ckpt       "${CKPT}" \
    --data_range "${DATA_RANGE}" \
    --outdir     "${OUTDIR}"

echo "Done. ${RANGE_TAG} member ${MEMBER} A2B saved to ${OUTDIR}"
