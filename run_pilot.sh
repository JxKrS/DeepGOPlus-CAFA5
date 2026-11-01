#!/usr/bin/env bash
# Pilot: do the output heads learn?  Trains dense, random, anc2vec on a data subset, same budget.
#
# Step 0 (no changes):   nohup bash run_pilot.sh step0 > /dev/null 2>&1 &
# Step 1 (unit rows):    HEADS="random anc2vec" nohup bash run_pilot.sh step1_norm --normalize-embeddings > /dev/null 2>&1 &
# Step 2 (+ prior bias): HEADS="random anc2vec" nohup bash run_pilot.sh step2_norm_prior --normalize-embeddings --bias-init prior > /dev/null 2>&1 &
# Watch:                 tail -f pilot/<label>/pilot.log
#
# Optional environment variables: HEADS="dense random anc2vec"  EPOCHS=3  TRAIN_FRACTION=0.1
#                                 VALID_FRACTION=0.25  SEED=1  BATCH_SIZE=16  DEVICE=gpu:0
# Flags after the label go to the embedding heads only (the dense head never gets them).
# Never touches data/model*.h5 or predictions. Close PyCharm/browsers first: RAM is tight.

set -Eeuo pipefail
cd "$(dirname "$0")"
LABEL="${1:?Usage: bash run_pilot.sh <label> [--normalize-embeddings] [--bias-init prior]}"; shift
FLAGS=("$@")
HEADS="${HEADS:-dense random anc2vec}"
EPOCHS="${EPOCHS:-3}"; TRAIN_FRACTION="${TRAIN_FRACTION:-0.1}"; VALID_FRACTION="${VALID_FRACTION:-0.25}"
SEED="${SEED:-1}"; BATCH_SIZE="${BATCH_SIZE:-16}"; DEVICE="${DEVICE:-gpu:0}"
EXPECTED_ENV="deepgoplus-cafa5"

mkdir -p "pilot/${LABEL}"
exec > >(tee -a "pilot/${LABEL}/pilot.log") 2>&1
export TF_CPP_MIN_LOG_LEVEL=1
trap 'echo "!!! FAILED (line ${LINENO}). See pilot/${LABEL}/pilot.log"' ERR
T0=$SECONDS
echo "Pilot ${LABEL}: heads='${HEADS}' flags='${FLAGS[*]:-}' epochs=${EPOCHS} train=${TRAIN_FRACTION} valid=${VALID_FRACTION} seed=${SEED} batch=${BATCH_SIZE}"

[[ "${CONDA_DEFAULT_ENV:-}" == "${EXPECTED_ENV}" ]] || { echo "!!! conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'"; exit 1; }
for f in data/terms.pkl data/train_data.pkl deepgoplus.py label_emb_head.py pilot_head.py pilot_summary.py utils.py aminoacids.py; do
    [[ -f "$f" ]] || { echo "!!! Missing required file: $f"; exit 1; }
done
python -m py_compile deepgoplus.py label_emb_head.py pilot_head.py pilot_summary.py

for HEAD in $HEADS; do
    echo; echo "=== [$(date '+%F %T')] ${HEAD}"
    EXTRA=()
    [[ "$HEAD" != "dense" ]] && EXTRA=("${FLAGS[@]}")
    python -u pilot_head.py --head "$HEAD" --label "$LABEL" --epochs "$EPOCHS" \
        --train-fraction "$TRAIN_FRACTION" --valid-fraction "$VALID_FRACTION" \
        --seed "$SEED" --batch-size "$BATCH_SIZE" --device "$DEVICE" "${EXTRA[@]}"
done

echo; echo "=== SUMMARY"
python pilot_summary.py "$LABEL" | tee "pilot/${LABEL}/summary.txt"
echo; echo "DONE in $(( (SECONDS - T0) / 60 )) min."
