#!/bin/bash
#SBATCH --job-name=i2i_cpa_tiles_grid
#SBATCH --output=logs_ensemble_grid/cpa_tiles_%A_%a.out
#SBATCH --error=logs_ensemble_grid/cpa_tiles_%A_%a.err

#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=paula
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --array=0-49   # 50 jobs = K=5 subsets x S=10 seeds, one member per task

# CPA per slide for one grid member, computed tile by tile (cpa_tiles.py).
#
# Replaces, for CPA, the four stitched stages
#   recon_ensemble_grid -> segment_psr_grid -> apply_he_mask_grid -> fill_tissue_holes_grid
# which write a reconstructed slide and three full-size masks per member per
# slide. This reads the A->B tiles directly and writes a few MB.
#
# Same array layout as train/infer_ensemble_*_grid.sh, so task i here reads the
# inference task i wrote:
#   tasks  0– 9  ->  data_001_007   model_01–10
#   tasks 10–19  ->  data_008_014
#   tasks 20–29  ->  data_015_021
#   tasks 30–39  ->  data_022_028
#   tasks 40–49  ->  data_029_035
#
# Reads   {GRID_ROOT}/{block}/model_small/inference/model_NN/{NNN}/images/
# Writes  {GRID_ROOT}/{block}/model_small/cpa_tiles/model_NN/
#
# Every path comes from the environment, so the DCLGAN grid needs no edit:
#   sbatch --export=ALL,FAMILY=dclgan I2I-Stain-Zoo/scripts/cpa_tiles_grid.sh
#
# MODE=check compares a finished member against its stitched-pipeline masks
# (wsi_masks_final/model_NN), where those exist -- the gate before trusting
# this route over the stitched one. CPU only, minutes:
#   sbatch --array=0 --export=ALL,MODE=check I2I-Stain-Zoo/scripts/cpa_tiles_grid.sh
#
# Submit from the parent directory of the repository.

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
# 2D decomposition: K=5 subsets x S=10 seeds
# -----------------------------
N_MEMBERS=10

RANGE_ID=$(( SLURM_ARRAY_TASK_ID / N_MEMBERS ))    # 0 … 4
MEMBER_ID=$(( SLURM_ARRAY_TASK_ID % N_MEMBERS ))   # 0 … 9

RANGE_STARTS=(1  8  15 22 29)
RANGE_ENDS=(  7  14 21 28 35)

RANGE_TAG=$(printf "data_%03d_%03d" "${RANGE_STARTS[$RANGE_ID]}" "${RANGE_ENDS[$RANGE_ID]}")
MEMBER=$(printf "%02d" $((MEMBER_ID + 1)))

# -----------------------------
# Paths — overridable via --export
# -----------------------------
PROJECT_ROOT=I2I-Stain-Zoo
MODE="${MODE:-run}"
FAMILY="${FAMILY:-cyclegan}"
GRID_ROOT="${GRID_ROOT:-/work2/bz66izin-VSproject/ensemble_grid/${FAMILY}}"
MODEL_SIZE="${MODEL_SIZE:-model_small}"
# Must match infer_ensemble_cyclegan_grid.sh: the test tiling and the cases it ran
TEST_A="${TEST_A:-/work2/bz66izin-VSproject/VS_Data/eval_imgs/no_overlap/testA/tiles/testA}"
DATA_RANGE="${DATA_RANGE:-1,5}"
# The same whole-slide footprint apply_he_mask_grid.sh applies
HE_MASKS="${HE_MASKS:-/work2/bz66izin-VSproject/HE_tissue}"
NNUNET_MODEL="${NNUNET_MODEL:-/work2/bz66izin-VSproject/nnunet/nnUNet_results/Dataset314_SR_light/nnUNetTrainer__nnUNetPlans__2d}"

ENSEMBLE_ROOT="${GRID_ROOT}/${RANGE_TAG}/${MODEL_SIZE}"
PRED_DIR="${ENSEMBLE_ROOT}/inference/model_${MEMBER}"
OUT_DIR="${ENSEMBLE_ROOT}/cpa_tiles/model_${MEMBER}"
OLD_MASKS="${ENSEMBLE_ROOT}/wsi_masks_final/model_${MEMBER}"

echo "TASK_ID=${SLURM_ARRAY_TASK_ID}  FAMILY=${FAMILY}  SUBSET=${RANGE_TAG}  MEMBER=${MEMBER}  MODE=${MODE}"
echo "Tiles    : ${PRED_DIR}"
echo "H&E      : ${TEST_A}  (cases ${DATA_RANGE})"
echo "H&E mask : ${HE_MASKS}"
echo "Output   : ${OUT_DIR}"

if [ "${MODE}" = "check" ]; then
    if [ ! -d "${OLD_MASKS}" ]; then
        echo "[ERROR] No stitched masks to check against: ${OLD_MASKS}"
        exit 1
    fi
    python "${PROJECT_ROOT}/cpa_tiles.py" --outdir "${OUT_DIR}" --check_old "${OLD_MASKS}"
    exit 0
fi

# -----------------------------
# Pre-flight
# -----------------------------
START=${DATA_RANGE%,*}
END=${DATA_RANGE#*,}
N_TODO=0
for i in $(seq "${START}" "${END}"); do
    NNN=$(printf "%03d" "${i}")
    [ -f "${OUT_DIR}/slides/${NNN}.json" ] && continue
    N_TODO=$((N_TODO + 1))
    if [ ! -d "${PRED_DIR}/${NNN}/images" ]; then
        echo "[ERROR] No A->B tiles for case ${NNN}: ${PRED_DIR}/${NNN}/images"
        echo "        Run infer_ensemble_${FAMILY}_grid.sh for this member, with a"
        echo "        --data_range covering ${DATA_RANGE}."
        exit 1
    fi
    if [ ! -f "${TEST_A}/${NNN}/tiles_metadata.csv" ]; then
        echo "[ERROR] No tiling metadata for case ${NNN}: ${TEST_A}/${NNN}/tiles_metadata.csv"
        exit 1
    fi
done
if [ "${N_TODO}" -eq 0 ]; then
    echo "[SKIP] Every case in ${DATA_RANGE} is done for ${RANGE_TAG} member ${MEMBER}."
    exit 0
fi
for D in "${HE_MASKS}" "${NNUNET_MODEL}"; do
    if [ ! -d "${D}" ]; then
        echo "[ERROR] Not found: ${D}"
        exit 1
    fi
done
python -c "import nnunetv2" 2>/dev/null || {
    echo "[ERROR] nnunetv2 is not importable in this environment."; exit 1; }

mkdir -p "${OUT_DIR}"

run_cmd() {
    echo "Running command:"
    printf ' %q' "$@"
    echo
    "$@"
}

run_cmd python "${PROJECT_ROOT}/cpa_tiles.py" \
    --he_tiles     "${TEST_A}" \
    --pred         "${PRED_DIR}" \
    --he_masks     "${HE_MASKS}" \
    --nnunet_model "${NNUNET_MODEL}" \
    --data_range   "${DATA_RANGE}" \
    --outdir       "${OUT_DIR}"

echo "Done. ${FAMILY} ${RANGE_TAG} member ${MEMBER} -> ${OUT_DIR}"
