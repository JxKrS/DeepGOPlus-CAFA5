#!/usr/bin/env bash
# Full DeepGOPlus retraining pipeline on CAFA 5, with logging for the report.
#
# Usage (from the repository root, with the conda env active):
#   conda activate deepgoplus-cafa5
#   PREP_ONLY=1 bash run_cafa5_training.sh                  # quick dry run: data prep + checks only
#   nohup bash run_cafa5_training.sh > /dev/null 2>&1 &     # full run in the background
#   tail -f runs/latest/pipeline.log
#
# Optional environment variables:
#   PREP_ONLY=1      stop before training
#   FORCE=1          run even if data/model.h5 already exists (it will be overwritten)
#   BATCH_SIZE=16    training batch size (default 16)
#   EVAL_FILE=...    path to the CAFA 5 ground-truth TSV
#                    (default data/cafa5_eval/eval_terms_no_knowledge_2025_03.tsv)

set -Eeuo pipefail

cd "$(dirname "$0")"
BATCH_SIZE="${BATCH_SIZE:-16}"
EVAL_FILE="${EVAL_FILE:-data/cafa5_eval/eval_terms_no_knowledge_2025_03.tsv}"
EXPECTED_ENV="deepgoplus-cafa5"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="runs/${RUN_ID}"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_ID" runs/latest

# everything printed from here on goes to the screen AND to runs/<id>/pipeline.log
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

export TF_CPP_MIN_LOG_LEVEL=1     # hides TensorFlow INFO lines (NUMA spam); warnings and errors stay
CURRENT="startup"
T_START=$SECONDS
trap 'echo "!!! FAILED during stage: ${CURRENT} (line ${LINENO}). See ${RUN_DIR}/${CURRENT}.log"' ERR

stage() {   # usage: stage NAME command...
    CURRENT="$1"; shift
    echo
    echo "=== [$(date '+%F %T')] START ${CURRENT}: $*"
    local t0=$SECONDS
    "$@" 2>&1 | tee "${RUN_DIR}/${CURRENT}.log"
    echo "=== [$(date '+%F %T')] END   ${CURRENT} ($((SECONDS - t0)) s)"
}

echo "Run ID: ${RUN_ID}   (logs in ${RUN_DIR})"

# ------------------------------------------------------------------ preflight
CURRENT="preflight"
if [[ "${CONDA_DEFAULT_ENV:-}" != "${EXPECTED_ENV}" ]]; then
    echo "!!! Active conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'. Run: conda activate ${EXPECTED_ENV}"
    exit 1
fi
for f in data/go.obo data/train_sequences.fasta data/train_terms.tsv data/testsuperset.fasta "${EVAL_FILE}" \
         cafa5_to_pandas.py deepgoplus_data.py deepgoplus.py utils.py aminoacids.py; do
    [[ -f "$f" ]] || { echo "!!! Missing required file: $f"; exit 1; }
done
python -m py_compile cafa5_to_pandas.py deepgoplus_data.py deepgoplus.py utils.py aminoacids.py \
    || { echo "!!! Python syntax error in one of the scripts (see above). Fix it before running."; exit 1; }
if [[ -f data/model.h5 && "${FORCE:-0}" != "1" ]]; then
    echo "!!! data/model.h5 already exists (old model?). Move it away or run with FORCE=1."
    exit 1
fi

{
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    python --version
    echo "--- GPU"
    nvidia-smi || echo "nvidia-smi not available"
    echo "--- TensorFlow"
    python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))" 2>/dev/null || echo "TensorFlow import failed"
    echo "--- disk"
    df -h .
    echo "--- GO file versions"
    grep -m1 '^data-version' data/go.obo || true
    echo "--- input files (size, md5)"
    ls -l data/go.obo data/train_sequences.fasta data/train_terms.tsv data/testsuperset.fasta "${EVAL_FILE}"
    md5sum data/go.obo data/train_sequences.fasta data/train_terms.tsv data/testsuperset.fasta "${EVAL_FILE}"
    echo "--- settings"
    echo "BATCH_SIZE=${BATCH_SIZE} EVAL_FILE=${EVAL_FILE} PREP_ONLY=${PREP_ONLY:-0}"
} 2>&1 | tee "${RUN_DIR}/environment.txt"
pip freeze > "${RUN_DIR}/pip_freeze.txt"
cp cafa5_to_pandas.py deepgoplus_data.py deepgoplus.py "${RUN_DIR}/"   # exact code used for this run

# ----------------------------------------------------------- data preparation
stage 1_prep_train   python -u cafa5_to_pandas.py train
stage 2_select_terms python -u deepgoplus_data.py
stage 3_prep_test    python -u cafa5_to_pandas.py test --eval-file "${EVAL_FILE}"

if [[ "${PREP_ONLY:-0}" == "1" ]]; then
    echo
    echo "PREP_ONLY=1: stopping before training. Check the logs in ${RUN_DIR}."
    exit 0
fi

# ------------------------------------------------------------------- training
stage 4_train python -u deepgoplus.py --batch-size "${BATCH_SIZE}"

# -------------------------------------------------------------------- summary
CURRENT="5_summary"
python - <<'EOF' 2>&1 | tee "${RUN_DIR}/5_summary.log"
import pandas as pd
df = pd.read_csv('data/training.csv')
best = df['val_loss'].idxmin()
print('epochs run        :', len(df))
print('best epoch (1-based):', int(df.loc[best, 'epoch']) + 1)
print('best val_loss     : %.5f' % df.loc[best, 'val_loss'])
print('train loss at best: %.5f' % df.loc[best, 'loss'])
print(df.to_string(index=False))
EOF

# ------------------------------------------------------------ keep artifacts
CURRENT="6_artifacts"
cp -v data/model.h5 data/training.csv data/terms.pkl data/predictions.pkl data/test_ids.txt "${RUN_DIR}/"

echo
echo "DONE in $(( (SECONDS - T_START) / 60 )) min. Everything for the report is in ${RUN_DIR}."
