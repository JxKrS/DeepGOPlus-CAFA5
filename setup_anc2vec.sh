#!/usr/bin/env bash
# Deterministically clone upstream Anc2Vec at its pinned commit and apply the
# clean-room v2 strict 2-relation (`is_a` + `part_of`) ontology closure patch.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

UPSTREAM_URL="https://github.com/aedera/anc2vec"
PINNED_COMMIT="d828ad7ce9606e98cd349a5c48d6fc825edcf4c1"
PATCH_FILE="$REPO_ROOT/patches/anc2vec_onto_2rel.patch"
TARGET_DIR="$REPO_ROOT/anc2vec_repo"
ONTO_PY="$TARGET_DIR/anc2vec/train/onto.py"
EXPECTED_SHA256="bae9770aa51a7d9921b812118da94197d55ae632a13b3c79cb8cd23cbd82819c"

if [[ ! -f "$PATCH_FILE" ]]; then
    echo "ERROR: Missing patch file: $PATCH_FILE" >&2
    exit 1
fi

if [[ -f "$ONTO_PY" ]]; then
    CURRENT_SHA="$(sha256sum "$ONTO_PY" | awk '{print $1}')"
    if [[ "$CURRENT_SHA" == "$EXPECTED_SHA256" ]]; then
        echo "[setup_anc2vec] OK: $ONTO_PY already present and verified ($EXPECTED_SHA256)."
        exit 0
    fi
fi

if [[ ! -d "$TARGET_DIR/.git" ]]; then
    echo "[setup_anc2vec] Cloning $UPSTREAM_URL into $TARGET_DIR ..."
    git clone "$UPSTREAM_URL" "$TARGET_DIR"
fi

echo "[setup_anc2vec] Checking out pinned commit $PINNED_COMMIT ..."
git -C "$TARGET_DIR" checkout "$PINNED_COMMIT"
git -C "$TARGET_DIR" checkout -- anc2vec/train/onto.py

echo "[setup_anc2vec] Applying strict 2-relation patch ($PATCH_FILE) ..."
git -C "$TARGET_DIR" apply "$PATCH_FILE"

GOT_SHA="$(sha256sum "$ONTO_PY" | awk '{print $1}')"
if [[ "$GOT_SHA" != "$EXPECTED_SHA256" ]]; then
    echo "ERROR: SHA-256 verification failed for $ONTO_PY" >&2
    echo "  Expected: $EXPECTED_SHA256" >&2
    echo "  Got:      $GOT_SHA" >&2
    exit 1
fi

echo "[setup_anc2vec] SUCCESS: Verified patched $ONTO_PY SHA-256 == $EXPECTED_SHA256"
