#!/usr/bin/env bash
# Evaluate ONE clean-room trained head on the CAFA 5 test set strictly using the 90%-train
# DIAMOND database (data/train_part.dmnd -> data/valid_diamond.res & data/test_diamond.res)
# and 90%-train annotations (data/train_part.pkl).
set -Eeuo pipefail
cd "$(dirname "$0")"
TAG="${1:?Usage: bash eval_head.sh <tag>   e.g. anc2vec_lap50_prior}"
MP="${MP:-2000}"
DRY_RUN="${DRY_RUN:-0}"
EXPECTED_ENV="deepgoplus-cafa5"
ALPHAS="metadata/alphas_validation_${TAG}.json"
mkdir -p results_cafa5 metadata
exec > >(tee -a "results_cafa5/eval_${TAG}.log") 2>&1
trap 'echo "!!! FAILED (line ${LINENO}). See results_cafa5/eval_${TAG}.log"' ERR
T0=$SECONDS
echo "Evaluating ${TAG}  mp=${MP}  dry_run=${DRY_RUN}  $(date '+%F %T')"

[[ "${CONDA_DEFAULT_ENV:-}" == "${EXPECTED_ENV}" ]] || { echo "!!! conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'"; exit 1; }
if [[ "${ALLOW_PARALLEL:-0}" != "1" ]] && pgrep -f "[r]un_head_variant|[d]eepgoplus.py" > /dev/null; then
    echo "!!! a training is still running. Wait until DONE, or set ALLOW_PARALLEL=1."; exit 1
fi
for f in data/train_part.pkl "data/valid_predictions_${TAG}.pkl" "data/predictions_${TAG}.pkl" data/valid_diamond.res \
         data/test_diamond.res data/terms.pkl metadata/alphas_start.json metadata/alphas_cnn_only.json \
         find_alphas.py evaluate_deepgoplus.py collect_results.py; do
    [[ -f "$f" ]] || { echo "!!! missing required file: $f"; exit 1; }
done
if [[ -f "$ALPHAS" || -f "results_cafa5/${TAG}_hybrid_mf.txt" ]]; then
    if [[ "${FORCE:-0}" == "1" ]]; then
        : > "$ALPHAS"
    else
        echo "!!! ${ALPHAS} or results for ${TAG} already exist. Use FORCE=1 to redo."; exit 1
    fi
fi

run() { echo "+ $*"; [[ "$DRY_RUN" == "1" ]] || "$@"; }
run_to() { local out="$1"; shift; echo "+ $* > ${out}"; [[ "$DRY_RUN" == "1" ]] || "$@" > "$out"; }

echo; echo "=== [$(date '+%T')] 1. alpha tuning on validation (strictly 90% train_part.pkl + valid_diamond.res)"
cp metadata/alphas_start.json "$ALPHAS"
for o in mf bp cc; do
    run python find_alphas.py -o "$o" -trdf data/train_part.pkl -tsdf "data/valid_predictions_${TAG}.pkl" \
        -dsf data/valid_diamond.res -mf metadata/alphas_start.json -omf "$ALPHAS" -mp "$MP"
done
[[ "$DRY_RUN" == "1" ]] || python -c "import json; print('tuned alphas:', json.load(open('${ALPHAS}'))['alphas'])"

echo; echo "=== [$(date '+%T')] 2. test: CNN-only and hybrid (strictly 90% train_part.pkl + test_diamond.res)"
for o in mf bp cc; do
    run_to "results_cafa5/${TAG}_cnn_only_${o}.txt" python evaluate_deepgoplus.py -o "$o" \
        -trdf data/train_part.pkl -dsf data/test_diamond.res \
        -tsdf "data/predictions_${TAG}.pkl" -mf metadata/alphas_cnn_only.json --out-dir results
    run_to "results_cafa5/${TAG}_hybrid_${o}.txt" python evaluate_deepgoplus.py -o "$o" \
        -trdf data/train_part.pkl -dsf data/test_diamond.res \
        -tsdf "data/predictions_${TAG}.pkl" -mf "$ALPHAS" --out-dir results
done

echo; echo "=== [$(date '+%T')] table"
[[ "$DRY_RUN" == "1" ]] || python collect_results.py
echo; echo "DONE in $(( (SECONDS - T0) / 60 )) min."
