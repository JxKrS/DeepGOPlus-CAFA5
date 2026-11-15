#!/usr/bin/env bash
# Overnight chain: build the TEXT embedding, pilot it, then (only if a strict check passes) run ONE
# full-length training with the pilot recipe.   Stages are independent: a failure is logged and the
# chain goes on with whatever still makes sense.
#
# Start (project folder, conda env deepgoplus-cafa5 active):
#   DRY_RUN=1 bash overnight.sh                                   # 1 minute: checks only, runs nothing
#   nohup bash overnight.sh > /dev/null 2>&1 & tail -f overnight/latest/overnight.log
#
# What it does, in order (times are my estimates, not measurements):
#   1. text embedding        create conda env "textembed" if missing, encode go.obo with BiomedBERT (CPU),
#                            PCA to 200-d, align to terms.pkl -> data/label_emb_text.npz     ~15-40 min
#   2. pilot A               text head, seed 1, same setting as step2_norm_prior                ~17 min
#   3. pilot B               random + anc2vec + text, seed 2, step2_norm_prior_s2               ~50 min
#   4. gate + full run       first head in FULL_CANDIDATES (default: text anc2vec random) whose pilots
#                            pass pilot_gate.py is trained for real (EXTRA = recipe)            ~7.5 h
#                            (nothing passes = no full run; the laptop simply stops)
#   Recipe (the only setting that was stable in the pilots so far): --normalize-embeddings --bias-init prior
#
# Optional environment variables: FULL_CANDIDATES="text anc2vec random"  FULL_EPOCHS=12  SEED=1
#   TEXT_FIELD=def|name_def|name   SKIP_FULL=1   DRY_RUN=1   TE_PY=/path/to/python-of-the-text-env
# Never overwrites existing model files: a head whose data/model_<tag>.h5 exists is skipped.

set -uo pipefail
cd "$(dirname "$0")"

EXPECTED_ENV="deepgoplus-cafa5"
TE_ENV="textembed"
RECIPE=(--normalize-embeddings --bias-init prior)
TAGSUFFIX="_norm_prior"
FULL_CANDIDATES="${FULL_CANDIDATES:-text anc2vec random}"
FULL_EPOCHS="${FULL_EPOCHS:-12}"
SEED="${SEED:-1}"
TEXT_FIELD="${TEXT_FIELD:-def}"
TEXT_MODEL="${TEXT_MODEL:-microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_FULL="${SKIP_FULL:-0}"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUT="overnight/${RUN_ID}"
mkdir -p "$OUT"
ln -sfn "$RUN_ID" overnight/latest
exec > >(tee -a "$OUT/overnight.log") 2>&1
export TF_CPP_MIN_LOG_LEVEL=1
T0=$SECONDS
STATUS="$OUT/status.txt"
: > "$STATUS"

say() { echo; echo "=== [$(date '+%F %T')] $*"; }
run() {   # run NAME cmd... : log, execute (or just print in a dry run), record the exit code
    local name="$1"; shift
    say "STAGE ${name}: $*"
    if [[ "$DRY_RUN" == "1" ]]; then echo "[dry-run] not executed"; echo "${name}: dry-run" >> "$STATUS"; return 0; fi
    local t=$SECONDS; "$@"; local rc=$?
    echo "${name}: exit ${rc} after $(( (SECONDS - t) / 60 )) min" | tee -a "$STATUS"
    return $rc
}

echo "Overnight chain ${RUN_ID}  dry_run=${DRY_RUN}  candidates='${FULL_CANDIDATES}'  recipe='${RECIPE[*]}'  text_field=${TEXT_FIELD}"
echo "Before sleeping: laptop plugged in, Windows 'sleep when plugged in' = Never, do not close the lid."

# ---------------------------------------------------------------- preflight (fatal)
[[ "${CONDA_DEFAULT_ENV:-}" == "${EXPECTED_ENV}" ]] || { echo "!!! conda env is '${CONDA_DEFAULT_ENV:-none}', expected '${EXPECTED_ENV}'"; exit 1; }
for f in data/go.obo data/terms.pkl data/train_data.pkl data/test_data.pkl deepgoplus.py label_emb_head.py pilot_head.py \
         pilot_summary.py pilot_gate.py text_embed.py run_pilot.sh run_head_variant.sh predict_valid.py prepare_valid.py; do
    [[ -f "$f" ]] || { echo "!!! missing required file: $f"; exit 1; }
done
grep -q "'text'" deepgoplus.py || { echo "!!! deepgoplus.py does not know --head text yet: run  python apply_text_head.py"; exit 1; }
grep -q '"text"' run_head_variant.sh || { echo "!!! run_head_variant.sh does not know text yet: run  python apply_text_head.py"; exit 1; }
python -m py_compile deepgoplus.py label_emb_head.py pilot_head.py pilot_summary.py pilot_gate.py text_embed.py || exit 1
for e in step2_norm_prior/anc2vec step2_norm_prior/random; do
    [[ -f "pilot/${e}/result.json" ]] || echo "note: pilot/${e}/result.json not found (the gate for that head needs both seeds' pilots)"
done
CONDA_BASE="$(conda info --base 2>/dev/null || true)"
TE_PY="${TE_PY:-${CONDA_BASE}/envs/${TE_ENV}/bin/python}"
echo "text-embedding python: ${TE_PY}  ($( [[ -x "$TE_PY" ]] && echo present || echo 'env will be created'))"
echo "free disk: $(df -h . | tail -1 | awk '{print $4}')  | free RAM: $(free -g | awk '/Mem:/{print $7}') GB available"

# ---------------------------------------------------------------- stage 1: text embedding
TEXT_OK=0
if [[ -f data/label_emb_text.npz ]]; then
    say "data/label_emb_text.npz exists: stage 1 skipped"; TEXT_OK=1
else
    if [[ ! -x "$TE_PY" ]]; then
        run create_env conda create -y -n "$TE_ENV" python=3.11
        TE_PY="$(conda info --base)/envs/${TE_ENV}/bin/python"
    fi
    if [[ "$DRY_RUN" == "1" ]] || ! "$TE_PY" -c "import torch, transformers, numpy" 2>/dev/null; then
        # CPU-only PyTorch (small, no CUDA mismatch); if that index is unreachable, the default (large) wheel
        run install_torch_cpu "$TE_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
            || run install_torch_default "$TE_PY" -m pip install torch
        run install_text_libs "$TE_PY" -m pip install numpy transformers
    fi
    if run encode "$TE_PY" text_embed.py encode --go-file data/go.obo --out data/text_raw.npz --field "$TEXT_FIELD" \
            --model "$TEXT_MODEL" \
       && run align python text_embed.py align --raw data/text_raw.npz --terms-file data/terms.pkl --out data/label_emb_text.npz
    then TEXT_OK=1; else echo "!!! text embedding failed: the text head is skipped tonight"; fi
    [[ "$DRY_RUN" == "1" ]] && TEXT_OK=1
fi

# ---------------------------------------------------------------- stage 2: pilots
missing_heads() {   # missing_heads LABEL -> heads (random anc2vec text) without a result for that label
    local lab="$1" h out=""
    for h in random anc2vec text; do
        [[ "$h" == "text" && "$TEXT_OK" != "1" ]] && continue
        [[ -f "pilot/${lab}/${h}/result.json" ]] || out="${out} ${h}"
    done
    echo "$out"
}
pilot() {   # pilot LABEL SEED
    local lab="$1" seed="$2" H; H="$(missing_heads "$lab")"
    if [[ -z "${H// /}" ]]; then say "pilot ${lab}: all heads already done"; return 0; fi
    HEADS="${H# }" SEED="$seed" EPOCHS=3 run "pilot_${lab}" bash run_pilot.sh "$lab" "${RECIPE[@]}"
}
pilot step2_norm_prior 1
pilot step2_norm_prior_s2 2

# ---------------------------------------------------------------- stage 3: gate + one full run
FULL_DONE=""
if [[ "$SKIP_FULL" == "1" ]]; then
    say "SKIP_FULL=1: no full run"
else
    for cand in $FULL_CANDIDATES; do
        [[ "$cand" == "text" && "$TEXT_OK" != "1" ]] && { echo "skip text (no embedding)"; continue; }
        tag="${cand}${TAGSUFFIX}"
        if [[ -f "data/model_${tag}.h5" ]]; then echo "skip ${cand}: data/model_${tag}.h5 already exists"; continue; fi
        say "GATE for ${cand}"
        if python pilot_gate.py "$cand" step2_norm_prior step2_norm_prior_s2 | tee -a "$STATUS"; then
            echo "gate PASSED for ${cand}: full training starts (about 7.5 h)"
            EXTRA="${RECIPE[*]}" EPOCHS="$FULL_EPOCHS" SEED="$SEED" run "full_${tag}" bash run_head_variant.sh "$cand"
            FULL_DONE="$cand"
            break
        else
            echo "gate FAILED for ${cand}: not trained"
        fi
    done
    [[ -z "$FULL_DONE" ]] && echo "NO full run started (no candidate passed, or all already trained)."
fi

# ---------------------------------------------------------------- report
say "REPORT"
{
    echo "Overnight chain ${RUN_ID} finished after $(( (SECONDS - T0) / 60 )) min. Text embedding ok: ${TEXT_OK}. Full run: ${FULL_DONE:-none}"
    echo; cat "$STATUS"
    for lab in step2_norm_prior step2_norm_prior_s2; do
        echo; echo "--- pilot summary: ${lab}"
        [[ "$DRY_RUN" == "1" ]] && { echo "(dry run)"; continue; }
        python pilot_summary.py "$lab" 2>&1 | head -40
    done
} | tee "$OUT/REPORT.txt"
echo "Report: ${OUT}/REPORT.txt   Full log: ${OUT}/overnight.log"
