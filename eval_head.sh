#!/usr/bin/env bash
# Evaluate ONE trained head on the CAFA 5 test set, with the same steps you ran for the baseline and
# the first Anc2vec run (taken from your shell history):
#   1. tune alpha per ontology on the validation split (Diamond built from the 90% train part, 2000 proteins)
#   2. test CNN-only (alpha from metadata/alphas_cnn_only.json) and hybrid (the tuned alphas)
#
# Usage (project folder, conda env deepgoplus-cafa5 active):
#   bash eval_head.sh text_norm_prior            # then random_norm_prior, then anc2vec_norm_prior
#   nohup bash eval_head.sh text_norm_prior > /dev/null 2>&1 & tail -F results_cafa5/eval_text_norm_prior.log
#
# Run ONE tag at a time and NOT while a training is running: alpha tuning filled your RAM before and
# could get the training killed. The script refuses to start while a training is running (ALLOW_PARALLEL=1 overrides).
# Optional environment variables: MP=2000  FORCE=1 (redo)  DRY_RUN=1 (print the commands only)
# Writes: metadata/alphas_validation_<tag>.json, results_cafa5/<tag>_cnn_only_<o>.txt, <tag>_hybrid_<o>.txt,
#         results_cafa5/eval_<tag>.log.   Then:  python collect_results.py

set -Eeuo pipefail
cd "$(dirname "$0")"
TAG="${1:?Usage: bash eval_head.sh <tag>   e.g. text_norm_prior}"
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
    echo "!!! a training is still running (pgrep shows it). Wait until it prints DONE, or set ALLOW_PARALLEL=1 at your own risk."; exit 1
fi
for f in data/train_part.pkl "data/valid_predictions_${TAG}.pkl" "data/predictions_${TAG}.pkl" data/valid_diamond.res \
         data/test_diamond.res data/terms.pkl data/train_data.pkl metadata/alphas_start.json metadata/alphas_cnn_only.json \
         find_alphas.py evaluate_deepgoplus.py collect_results.py; do
    [[ -f "$f" ]] || { echo "!!! missing required file: $f"; exit 1; }
done
if [[ -f "$ALPHAS" || -f "results_cafa5/${TAG}_hybrid_mf.txt" ]]; then
    if [[ "${FORCE:-0}" == "1" ]]; then rm -f "$ALPHAS"; else
        echo "!!! ${ALPHAS} or results for ${TAG} already exist. find_alphas.py would CONTINUE from that file. Use FORCE=1 to redo."; exit 1
    fi
fi

run() { echo "+ $*"; [[ "$DRY_RUN" == "1" ]] || "$@"; }
run_to() { local out="$1"; shift; echo "+ $* > ${out}"; [[ "$DRY_RUN" == "1" ]] || "$@" > "$out"; }

echo; echo "=== [$(date '+%T')] 1. alpha tuning on validation (one ontology at a time)"
for o in mf bp cc; do
    run python find_alphas.py -o "$o" -trdf data/train_part.pkl -tsdf "data/valid_predictions_${TAG}.pkl" \
        -dsf data/valid_diamond.res -mf metadata/alphas_start.json -omf "$ALPHAS" -mp "$MP"
done
[[ "$DRY_RUN" == "1" ]] || python -c "import json; print('tuned alphas:', json.load(open('${ALPHAS}'))['alphas'])"

echo; echo "=== [$(date '+%T')] 2. test: CNN-only and hybrid"
for o in mf bp cc; do
    run_to "results_cafa5/${TAG}_cnn_only_${o}.txt" python evaluate_deepgoplus.py -o "$o" \
        -tsdf "data/predictions_${TAG}.pkl" -mf metadata/alphas_cnn_only.json
    run_to "results_cafa5/${TAG}_hybrid_${o}.txt" python evaluate_deepgoplus.py -o "$o" \
        -tsdf "data/predictions_${TAG}.pkl" -mf "$ALPHAS"
done

echo; echo "=== [$(date '+%T')] table"
[[ "$DRY_RUN" == "1" ]] || python collect_results.py
echo; echo "DONE in $(( (SECONDS - T0) / 60 )) min."
