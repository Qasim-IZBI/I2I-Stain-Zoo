#!/bin/bash
#SBATCH --job-name=i2i_ens_cd_full
#SBATCH --output=logs_ensemble_grid/cyclediffusion_full_train_%A_%a.out
#SBATCH --error=logs_ensemble_grid/cyclediffusion_full_train_%A_%a.err

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=clara
#SBATCH --exclude=clara[02,04-08]
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --array=0-9   # 10 jobs = 1 training set x S=10 seeds

# Full-data baseline for the crossed CycleDiffusion grid: a conventional deep
# ensemble of S = 10 seeds, every member trained on ALL of folders 001–035.
#
#   tasks 0–9  ->  folders 001–035   seeds 1–10
#
# WHY. The grid (train_ensemble_cyclediffusion_grid.sh) partitions the same 35 slides
# into five disjoint subsets of seven. This ensemble pools them instead, so the
# only difference between the two is POOLED vs PARTITIONED — same slides, same
# generator size, same steps, same seeds. It answers "why not just train a
# standard deep ensemble on everything?": it has a procedural term only, and is
# the baseline the grid's data-exposure term has to beat.
#
# Expect its ensemble mean to be the more ACCURATE of the two (each member sees
# 5x the data of a grid member). The comparison the grid has to win is
# calibration, not accuracy.
#
# Kept under ensemble_grid/ as one more single-fold block, data_001_035/, so
# every downstream tool takes it as `--fold .../data_001_035/model_small/...`.
# With one fold, uncertainty_phi.decompose and cpa_ensemble.py report the data
# component as undefined rather than failing.
#
# NOT the BMVC-era flat ensembles under ensemble/: those are medium-sized and
# trained on 001–030, so they differ in size and data, not only in pooling.
#
# NO --amp, as in the grid: train.py disables it for cyclediffusion anyway.
#
# Submit from the parent directory of the repository:
#   sbatch I2I-Stain-Zoo/scripts/train_ensemble_cyclediffusion_full.sh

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

RANGE_START=1
RANGE_END=35
DATA_RANGE="${RANGE_START},${RANGE_END}"
RANGE_TAG=$(printf "data_%03d_%03d" "${RANGE_START}" "${RANGE_END}")

MEMBER=$(printf "%02d" $((MEMBER_ID + 1)))   # 01 … 10
SEED=$((MEMBER_ID + 1))                       # 1  … 10, as in the grid

PROJECT_ROOT=I2I-Stain-Zoo
DATA_DIR=/work2/bz66izin-VSproject/VS_Data
DATA_A="${DATA_DIR}/QP_HE/tiles/trainA/"
DATA_B="${DATA_DIR}/QP_SR/tiles/trainB/"

# small CycleDiffusion: base=48, channel_mult=1,2,2,4, num_res_blocks=1 —
# identical to the grid.
CD_BASE=48
CD_MULT="1,2,2,4"
CD_RESBLOCKS=1

# 750k by default, matching the CycleDiffusion grid. If the grid was run with an
# override, pass the SAME one here or the two are not comparable:
#   sbatch --export=ALL,STEPS=500000 I2I-Stain-Zoo/scripts/train_ensemble_cyclediffusion_full.sh
STEPS=${STEPS:-750000}

# Checkpoint every 50k so a 48h timeout loses little; re-submit to resume.
SAVE_STEPS=${SAVE_STEPS:-50000}

OUTPUT_DIR=/work2/bz66izin-VSproject/ensemble_grid/cyclediffusion/${RANGE_TAG}/model_small/models/model_${MEMBER}

echo "TASK_ID=${SLURM_ARRAY_TASK_ID}  DATA=${DATA_RANGE} (${RANGE_TAG})  MEMBER=${MEMBER}  SEED=${SEED}"
echo "Output : ${OUTPUT_DIR}"

# -----------------------------
# Pre-flight
# -----------------------------
if [ -f "${OUTPUT_DIR}/checkpoints/step_${STEPS}.pt" ]; then
    echo "[SKIP] step_${STEPS}.pt already present — ${RANGE_TAG} member ${MEMBER} is done."
    exit 0
fi

# Every folder must exist: datasets/common.py raises FileNotFoundError on the
# first missing one, so catch it here instead of inside the dataloader.
MISSING=""
for D in "${DATA_A}" "${DATA_B}"; do
    if [ ! -d "${D}" ]; then
        echo "[ERROR] Data directory not found: ${D}"
        exit 1
    fi
    for i in $(seq "${RANGE_START}" "${RANGE_END}"); do
        SUB=$(printf "%s/%03d/images" "${D%/}" "${i}")
        [ -d "${SUB}" ] || MISSING="${MISSING}\n    ${SUB}"
    done
done
if [ -n "${MISSING}" ]; then
    echo "[ERROR] --data_range ${DATA_RANGE} names folders that do not exist:"
    printf "%b\n" "${MISSING}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

run_cmd() {
    echo "Running command:"
    printf ' %q' "$@"
    echo
    "$@"
}

# train.py auto-resumes from the latest checkpoint under ${OUTPUT_DIR}/checkpoints/.
run_cmd python "${PROJECT_ROOT}/train.py" \
    --model cyclediffusion \
    --steps "${STEPS}" \
    --save_steps "${SAVE_STEPS}" \
    --cd_base_channels "${CD_BASE}" \
    --cd_channel_mult "${CD_MULT}" \
    --cd_num_res_blocks "${CD_RESBLOCKS}" \
    --dataA "${DATA_A}" \
    --dataB "${DATA_B}" \
    --data_range "${DATA_RANGE}" \
    --seed "${SEED}" \
    --output "${OUTPUT_DIR}"

echo "Done. ${RANGE_TAG} member ${MEMBER} saved to ${OUTPUT_DIR}"
