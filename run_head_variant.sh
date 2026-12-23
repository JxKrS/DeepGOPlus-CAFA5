#!/usr/bin/env bash
# Unified clean-room Stage 2 training wrapper for GO-term-embedding variants (HIGH-01, LOW-01 fix).
# Controlled regime: FP16, batch_size=64, lr=3e-4, patience=4, seed=1, shuffle=True, mask_roots=True.
set -Eeuo pipefail
cd "$(dirname "$0")"

HEAD="${1:-}"
[[ "$HEAD" == "dense" || "$HEAD" == "anc2vec" || "$HEAD" == "random" || "$HEAD" == "text" || "$HEAD" == "cooc" ]] || {
    echo "Usage: bash run_head_variant.sh dense|anc2vec|random|text|cooc"; exit 1;
}
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
PATIENCE="${PATIENCE:-4}"
EPOCHS="${EPOCHS:-12}"
SEED="${SEED:-1}"
DEVICE="${DEVICE:-gpu:0}"
EXTRA="${EXTRA:-}"
EXPECTED_ENV="deepgoplus-cafa5"

if [[ "${CONDA_DEFAULT_ENV:-}" != "${EXPECTED_ENV}" ]]; then
    echo "!!! Active conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'"; exit 1
fi
for f in data/go.obo data/terms.pkl data/train_part.pkl data/valid_data.pkl data/test_data.pkl \
         deepgoplus.py label_emb_head.py predict_valid.py utils.py aminoacids.py; do
    [[ -f "$f" ]] || { echo "!!! Missing required file: $f"; exit 1; }
done
python -m py_compile deepgoplus.py label_emb_head.py predict_valid.py

RUN_ID="$(date +%Y%m%d_%H%M%S)_${HEAD}"
RUN_DIR="runs/${RUN_ID}"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_ID" runs/latest
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1
export TF_CPP_MIN_LOG_LEVEL=1

python -u deepgoplus.py --fp16 --mask-roots --head "$HEAD" --seed "$SEED" \
    --batch-size "$BATCH_SIZE" --lr "$LR" --patience "$PATIENCE" --epochs "$EPOCHS" \
    --train-part-file data/train_part.pkl --valid-data-file data/valid_data.pkl \
    --device "$DEVICE" $EXTRA 2>&1 | tee "${RUN_DIR}/train.log"

echo "DONE in ${RUN_DIR}."
