#!/bin/bash
#SBATCH --job-name=i2i_cpa_ensemble
#SBATCH --output=logs_ensemble_grid/cpa_ensemble_%j.out
#SBATCH --error=logs_ensemble_grid/cpa_ensemble_%j.err

#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=paula
#SBATCH --ntasks=1

# Ensemble CPA over the whole grid (cpa_ensemble.py): per slide the mean over
# all 50 members, the variance over members split into procedural (seed) and
# data-exposure (subset), and the MAE of the ensemble-mean CPA against real SR.
#
# Reads   {GRID_ROOT}/{block}/model_small/cpa_tiles/model_NN/   (cpa_tiles_grid.sh)
# Writes  {OUTDIR}/per_member.csv, per_slide.csv, summary.json
#
# One job, CPU only, seconds of work -- the real masks are the only large read.
#
# The real reference defaults to the finished real-SR masks compare_psr_all_configs.sh
# scores against, keyed with --strip_prefix (SR_x <-> HE_x). Point REAL_MASKS
# elsewhere, or set REAL_TILES to a cpa_tiles.py run over real SR tiles instead.
#
#   sbatch I2I-Stain-Zoo/scripts/cpa_ensemble_grid.sh
#   sbatch --export=ALL,FAMILY=dclgan I2I-Stain-Zoo/scripts/cpa_ensemble_grid.sh

set -eo pipefail

module purge
module load Anaconda3/2025.06-1

eval "$(conda shell.bash hook)"
set +u
conda activate i2istain
set -u

echo "Host: $(hostname)"
mkdir -p logs_ensemble_grid

PROJECT_ROOT=I2I-Stain-Zoo
FAMILY="${FAMILY:-cyclegan}"
GRID_ROOT="${GRID_ROOT:-/work2/bz66izin-VSproject/ensemble_grid/${FAMILY}}"
MODEL_SIZE="${MODEL_SIZE:-model_small}"
N_MEMBERS="${N_MEMBERS:-10}"
REAL_MASKS="${REAL_MASKS:-/work2/bz66izin-VSproject/psr_masks/real/psr_masks_wsi_final}"
REAL_TILES="${REAL_TILES:-}"
STRIP_PREFIX="${STRIP_PREFIX:-1}"
OUTDIR="${OUTDIR:-${GRID_ROOT}/cpa_ensemble}"

RANGE_STARTS=(1  8  15 22 29)
RANGE_ENDS=(  7  14 21 28 35)

FOLD_ARGS=()
MISSING=()
for i in "${!RANGE_STARTS[@]}"; do
    TAG=$(printf "data_%03d_%03d" "${RANGE_STARTS[$i]}" "${RANGE_ENDS[$i]}")
    D="${GRID_ROOT}/${TAG}/${MODEL_SIZE}/cpa_tiles"
    N=$(ls -d "${D}"/model_* 2>/dev/null | wc -l)
    echo "  ${TAG}: ${N}/${N_MEMBERS} members"
    [ "${N}" -ne "${N_MEMBERS}" ] && MISSING+=("${TAG}(${N})")
    FOLD_ARGS+=(--fold "${D}")
done
# A short block would still produce a table -- over fewer members, with nothing
# in the output to show it. Refuse instead.
if [ "${#MISSING[@]}" -gt 0 ]; then
    echo "[ERROR] Blocks short of ${N_MEMBERS} members: ${MISSING[*]}"
    echo "        Finish cpa_tiles_grid.sh for them, or set N_MEMBERS if the design changed."
    exit 1
fi

REAL_ARGS=()
if [ -n "${REAL_TILES}" ]; then
    REAL_ARGS=(--real_tiles "${REAL_TILES}")
elif [ -n "${REAL_MASKS}" ]; then
    if [ ! -d "${REAL_MASKS}" ]; then
        echo "[ERROR] Real masks not found: ${REAL_MASKS}"
        exit 1
    fi
    REAL_ARGS=(--real_masks "${REAL_MASKS}")
fi
[ "${STRIP_PREFIX}" = "1" ] && REAL_ARGS+=(--strip_prefix)

run_cmd() {
    echo "Running command:"
    printf ' %q' "$@"
    echo
    "$@"
}

run_cmd python "${PROJECT_ROOT}/cpa_ensemble.py" \
    "${FOLD_ARGS[@]}" \
    --expect_members "${N_MEMBERS}" \
    "${REAL_ARGS[@]}" \
    --outdir "${OUTDIR}"

echo "Done -> ${OUTDIR}"
