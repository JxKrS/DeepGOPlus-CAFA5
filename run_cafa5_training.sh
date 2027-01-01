#!/usr/bin/env bash
# Clean-room DeepGOPlus data preparation + unified Stage 2 baseline training wrapper.
set -Eeuo pipefail

cd "$(dirname "$0")"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
PATIENCE="${PATIENCE:-4}"
SEED="${SEED:-1}"
EVAL_FILE="${EVAL_FILE:-data/cafa5_eval/eval_terms_no_knowledge_2025_03.tsv}"
EXPECTED_ENV="deepgoplus-cafa5"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="runs/${RUN_ID}"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_ID" runs/latest
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

export TF_CPP_MIN_LOG_LEVEL=1
CURRENT="startup"
T_START=$SECONDS
trap 'echo "!!! FAILED during stage: ${CURRENT} (line ${LINENO}). See ${RUN_DIR}/${CURRENT}.log"' ERR

stage() {
    CURRENT="$1"; shift
    echo
    echo "=== [$(date '+%F %T')] START ${CURRENT}: $*"
    local t0=$SECONDS
    "$@" 2>&1 | tee "${RUN_DIR}/${CURRENT}.log"
    echo "=== [$(date '+%F %T')] END   ${CURRENT} ($((SECONDS - t0)) s)"
}

if [[ "${CONDA_DEFAULT_ENV:-}" != "${EXPECTED_ENV}" ]]; then
    echo "!!! Active conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'."; exit 1
fi
for f in data/go.obo data/train_sequences.fasta data/train_terms.tsv data/testsuperset.fasta "${EVAL_FILE}" \
         cafa5_to_pandas.py prepare_valid.py deepgoplus_data.py deepgoplus.py utils.py aminoacids.py; do
    [[ -f "$f" ]] || { echo "!!! Missing required file: $f"; exit 1; }
done
python -m py_compile cafa5_to_pandas.py prepare_valid.py deepgoplus_data.py deepgoplus.py utils.py aminoacids.py

stage 1_prep_train   python -u cafa5_to_pandas.py train --out-file data/train_data.pkl
stage 2_prep_test    python -u cafa5_to_pandas.py test --train-file data/train_data.pkl --eval-file "${EVAL_FILE}" --out-file data/test_data.pkl
stage 3_split_dedup  python -u prepare_valid.py --data-file data/train_data.pkl --split 0.9 --seed 0 --train-out data/train_part.pkl --valid-out data/valid_data.pkl
stage 4_select_terms python -u deepgoplus_data.py --data-file data/train_part.pkl --out-terms-file data/terms.pkl --min-count 50

if [[ "${PREP_ONLY:-0}" == "1" ]]; then
    echo "PREP_ONLY=1: stopping after clean-room data preparation. Logs in ${RUN_DIR}."
    exit 0
fi

stage 5_train python -u deepgoplus.py --fp16 --batch-size "${BATCH_SIZE}" --lr "${LR}" --patience "${PATIENCE}" --seed "${SEED}" \
    --train-part-file data/train_part.pkl --valid-data-file data/valid_data.pkl --valid-out-file data/valid_predictions.pkl
echo "DONE in $(( (SECONDS - T_START) / 60 )) min. Logs in ${RUN_DIR}."
