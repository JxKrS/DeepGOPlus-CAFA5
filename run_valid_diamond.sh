#!/usr/bin/env bash
# Build strictly 90%-train DIAMOND DB (data/train_part.dmnd) and search BOTH validation
# and held-out test queries exclusively against data/train_part.dmnd (CRIT-02 fix).
set -Eeuo pipefail
cd "$(dirname "$0")"

python diamond_data.py -df data/train_part.pkl -o data/train_part.fa
python diamond_data.py -df data/valid_data.pkl -o data/valid_data.fa
python diamond_data.py -df data/test_data.pkl  -o data/test_data.fa

diamond makedb --in data/train_part.fa -d data/train_part
diamond blastp -d data/train_part.dmnd --more-sensitive -t /tmp -q data/valid_data.fa \
    --outfmt 6 qseqid sseqid bitscore -o data/valid_diamond.res
diamond blastp -d data/train_part.dmnd --more-sensitive -t /tmp -q data/test_data.fa \
    --outfmt 6 qseqid sseqid bitscore -o data/test_diamond.res

wc -l data/valid_diamond.res data/test_diamond.res
