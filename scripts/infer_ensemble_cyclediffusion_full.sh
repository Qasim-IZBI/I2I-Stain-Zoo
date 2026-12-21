#!/bin/bash
#SBATCH --job-name=i2i_ens_cd_full_infer
#SBATCH --output=logs_ensemble_grid/cyclediffusion_full_infer_%A_%a.out
#SBATCH --error=logs_ensemble_grid/cyclediffusion_full_infer_%A_%a.err

#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=paula
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --array=0-49   # 50 jobs = S=10 members x N_WSIS=5 test WSIs

# A→B inference for the full-data CycleDiffusion baseline ensemble
# (train_ensemble_cyclediffusion_full.sh).
#
# ONE JOB PER MEMBER x WSI, unlike the GAN scripts: DDIM inversion plus decoding
# at --cd_steps 200 each way is ~400 UNet passes per tile, so one member over the
# whole test set does not fit a job. Layout:
#   tasks  0– 4  ->  member 01, WSI 1–5
#   tasks  5– 9  ->  member 02, WSI 1–5   …
#   tasks 45–49  ->  member 10, WSI 1–5
#
# Output: data_001_035/model_small/inference/model_{NN}/{NNN}/images/
# — the same layout the GAN scripts produce, since inference.py mirrors the
# input tree; each task writes only its own WSI's subdirectory.
#
# Same test set as infer_ensemble_cyclegan_{grid,full}.sh. For the 20-case
# cohorts, without editing:
#   sbatch --array=0-199 --export=ALL,TEST_A=/path/testA,N_WSIS=20 \
#       I2I-Stain-Zoo/scripts/infer_ensemble_cyclediffusion_full.sh
#
# A task that hits the wall can be re-submitted: a WSI is skipped only when
# every input tile has an output, and a partial one is resumed.
#
# Submit from the parent directory of the repository:
#   sbatch I2I-Stain-Zoo/scripts/infer_ensemble_cyclediffusion_full.sh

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
# S=10 members x N_WSIS test WSIs
# -----------------------------
N_WSIS=${N_WSIS:-5}
MEMBER_ID=$(( SLURM_ARRAY_TASK_ID / N_WSIS ))   # 0 … 9
WSI_ID=$(( SLURM_ARRAY_TASK_ID % N_WSIS ))      # 0 … N_WSIS-1

if [ "${MEMBER_ID}" -ge 10 ]; then
    echo "[ERROR] Task ${SLURM_ARRAY_TASK_ID} maps to member $((MEMBER_ID + 1)); only 10 exist."
    echo "        The array must be 0-$((10 * N_WSIS - 1)) for N_WSIS=${N_WSIS}."
    exit 1
fi

MEMBER=$(printf "%02d" $((MEMBER_ID + 1)))     # 01 … 10
WSI_NUM=$((WSI_ID + 1))
WSI_FOLDER=$(printf "%03d" "${WSI_NUM}")
DATA_RANGE="${WSI_NUM},${WSI_NUM}"

RANGE_TAG=data_001_035

PROJECT_ROOT=I2I-Stain-Zoo
TEST_A=${TEST_A:-/work2/bz66izin-VSproject/VS_Data/eval_imgs/no_overlap/testA/tiles/testA}

# Must match the STEPS the members were trained with (750k unless overridden there).
STEPS=${STEPS:-750000}
# DDIM steps each way; 200 is the study setting.
CD_STEPS=${CD_STEPS:-200}

GRID_ROOT=${GRID_ROOT:-/work2/bz66izin-VSproject/ensemble_grid}
ENSEMBLE_ROOT=${GRID_ROOT}/cyclediffusion/${RANGE_TAG}/model_small
CKPT="${ENSEMBLE_ROOT}/models/model_${MEMBER}/checkpoints/step_${STEPS}.pt"
OUTDIR="${ENSEMBLE_ROOT}/inference/model_${MEMBER}"
IN_DIR="${TEST_A%/}/${WSI_FOLDER}/images"
OUT_WSI="${OUTDIR}/${WSI_FOLDER}/images"

echo "TASK_ID=${SLURM_ARRAY_TASK_ID}  DATA=${RANGE_TAG}  MEMBER=${MEMBER}  WSI=${WSI_FOLDER}"
echo "Checkpoint : ${CKPT}"
echo "Output     : ${OUT_WSI}"

# -----------------------------
# Pre-flight
# -----------------------------
if [ ! -f "${CKPT}" ]; then
    echo "[ERROR] Checkpoint not found: ${CKPT}"
    echo "        Run train_ensemble_cyclediffusion_full.sh first (with the same STEPS)."
    exit 1
fi

if [ ! -d "${IN_DIR}" ]; then
    echo "[ERROR] Test tiles not found: ${IN_DIR}"
    exit 1
fi

count_tiles() {
    # A missing directory is 0 tiles, not an error: under pipefail a failing
    # find would kill the job on every fresh run.
    [ -d "$1" ] || { echo 0; return; }
    find "$1" -maxdepth 1 -type f \( -iname '*.tif' -o -iname '*.tiff' -o -iname '*.png' \
        -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.bmp' -o -iname '*.webp' \) 2>/dev/null | wc -l | tr -d " "
}

N_IN=$(count_tiles "${IN_DIR}")
N_OUT=$(count_tiles "${OUT_WSI}")

RESUME=()
if [ "${N_OUT}" -ge "${N_IN}" ] && [ "${N_IN}" -gt 0 ]; then
    echo "[SKIP] WSI ${WSI_FOLDER} complete: ${N_OUT}/${N_IN} tiles."
    exit 0
elif [ "${N_OUT}" -gt 0 ]; then
    # Partial run. The newest tile may have been cut off mid-write, so drop it
    # here: inference.py --resume re-does only the newest tile in the WHOLE
    # outdir, which with WSIs running in parallel may belong to another task.
    NEWEST=$(ls -t "${OUT_WSI}" | head -1)
    echo "[RESUME] ${N_OUT}/${N_IN} tiles present; removing newest (${NEWEST}) and resuming."
    rm -f "${OUT_WSI}/${NEWEST}"
    RESUME=(--resume)
fi

mkdir -p "${OUTDIR}"

run_cmd() {
    echo "Running command:"
    printf ' %q' "$@"
    echo
    "$@"
}

run_cmd python "${PROJECT_ROOT}/inference.py" \
    --model      cyclediffusion \
    --direction  A2B \
    --data       "${TEST_A}" \
    --ckpt       "${CKPT}" \
    --data_range "${DATA_RANGE}" \
    --cd_steps   "${CD_STEPS}" \
    --outdir     "${OUTDIR}" \
    ${RESUME[@]+"${RESUME[@]}"}

N_OUT=$(count_tiles "${OUT_WSI}")
if [ "${N_OUT}" -lt "${N_IN}" ]; then
    echo "[ERROR] WSI ${WSI_FOLDER}: only ${N_OUT}/${N_IN} tiles written."
    exit 1
fi

echo "Done. Member ${MEMBER} WSI ${WSI_FOLDER}: ${N_OUT} tiles in ${OUT_WSI}"
