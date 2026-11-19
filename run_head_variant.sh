#!/usr/bin/env bash
# Train and check one GO-term-embedding variant of DeepGOPlus, with logging.
#
# Usage (repository root, conda env active):
#   nohup bash run_head_variant.sh anc2vec > /dev/null 2>&1 &
#   nohup bash run_head_variant.sh random  > /dev/null 2>&1 &
#   tail -f runs/latest/pipeline.log
#
# Optional environment variables:
#   BATCH_SIZE=16   EPOCHS=12   SEED=1   DEVICE=gpu:0   FORCE=1
#   EXTRA="--trainable-embeddings" and/or "--normalize-embeddings" and/or "--bias-init prior"
# Files written (never touches the baseline data/model.h5):
#   data/model_<tag>.h5  data/training_<tag>.csv  data/predictions_<tag>.pkl  data/valid_predictions_<tag>.pkl
#   <tag> = anc2vec | random, plus _norm, _prior, _trainable when the matching flag is in EXTRA

set -Eeuo pipefail
cd "$(dirname "$0")"

HEAD="${1:-}"
[[ "$HEAD" == "anc2vec" || "$HEAD" == "random" || "$HEAD" == "text" || "$HEAD" == "cooc" ]] || { echo "Usage: bash run_head_variant.sh anc2vec|random|text|cooc"; exit 1; }
BATCH_SIZE="${BATCH_SIZE:-16}"; EPOCHS="${EPOCHS:-12}"; SEED="${SEED:-1}"; DEVICE="${DEVICE:-gpu:0}"
EXTRA="${EXTRA:-}"
TAG="$HEAD"   # same order as head_tag() in deepgoplus.py
[[ "$EXTRA" == *"--normalize-embeddings"* ]] && TAG="${TAG}_norm"
[[ "$EXTRA" == *"--bias-init prior"* || "$EXTRA" == *"--bias-init=prior"* ]] && TAG="${TAG}_prior"
[[ "$EXTRA" == *"--trainable-embeddings"* ]] && TAG="${TAG}_trainable"
EXPECTED_ENV="deepgoplus-cafa5"

RUN_ID="$(date +%Y%m%d_%H%M%S)_${TAG}"
RUN_DIR="runs/${RUN_ID}"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_ID" runs/latest
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1
export TF_CPP_MIN_LOG_LEVEL=1
trap 'echo "!!! FAILED (line ${LINENO}). See ${RUN_DIR}/pipeline.log"' ERR
T_START=$SECONDS
echo "Run ID: ${RUN_ID}  head=${HEAD} tag=${TAG} batch=${BATCH_SIZE} epochs=${EPOCHS} seed=${SEED} device=${DEVICE} extra='${EXTRA}'"

if [[ "${CONDA_DEFAULT_ENV:-}" != "${EXPECTED_ENV}" ]]; then
    echo "!!! Active conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'"; exit 1
fi
for f in data/go.obo data/terms.pkl data/train_data.pkl data/test_data.pkl "data/label_emb_${HEAD}.npz" \
         deepgoplus.py label_emb_head.py predict_valid.py prepare_valid.py utils.py aminoacids.py; do
    [[ -f "$f" ]] || { echo "!!! Missing required file: $f"; exit 1; }
done
python -m py_compile deepgoplus.py label_emb_head.py predict_valid.py prepare_valid.py
if [[ -f "data/model_${TAG}.h5" && "${FORCE:-0}" != "1" ]]; then
    echo "!!! data/model_${TAG}.h5 already exists. Move it away or run with FORCE=1."; exit 1
fi
pip freeze > "${RUN_DIR}/pip_freeze.txt"
md5sum data/terms.pkl data/train_data.pkl data/test_data.pkl "data/label_emb_${HEAD}.npz" > "${RUN_DIR}/inputs.md5"
cp deepgoplus.py label_emb_head.py "${RUN_DIR}/"
[[ -f data/valid_data.pkl ]] || python -u prepare_valid.py --expect-valid "$(python - <<'PY'
import pandas as pd; n = len(pd.read_pickle('data/train_data.pkl')); print(n - int(n * 0.9))
PY
)"

echo; echo "=== [$(date '+%F %T')] TRAIN"
python -u deepgoplus.py --head "$HEAD" --seed "$SEED" --batch-size "$BATCH_SIZE" --epochs "$EPOCHS" \
    --device "$DEVICE" $EXTRA 2>&1 | tee "${RUN_DIR}/train.log"

echo; echo "=== [$(date '+%F %T')] VALIDATION PREDICTIONS"
python -u predict_valid.py --model-file "data/model_${TAG}.h5" --out-file "data/valid_predictions_${TAG}.pkl" \
    --batch-size "$BATCH_SIZE" --training-csv "data/training_${TAG}.csv" 2>&1 | tee "${RUN_DIR}/valid_predictions.log"

echo; echo "=== SUMMARY"
python - <<PY 2>&1 | tee "${RUN_DIR}/summary.log"
import pandas as pd
df = pd.read_csv('data/training_${TAG}.csv')
b = df['val_loss'].idxmin()
print('epochs run          :', len(df))
print('best epoch (1-based):', int(df.loc[b, 'epoch']) + 1)
print('best val_loss       : %.5f' % df.loc[b, 'val_loss'])
print(df.to_string(index=False))
PY
cp -v "data/model_${TAG}.h5" "data/training_${TAG}.csv" "data/predictions_${TAG}.pkl" "data/valid_predictions_${TAG}.pkl" "${RUN_DIR}/"
echo; echo "DONE in $(( (SECONDS - T_START) / 60 )) min. Everything for the report is in ${RUN_DIR}."
