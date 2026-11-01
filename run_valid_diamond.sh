#!/usr/bin/env bash
# Diamond scores for the validation proteins, searching ONLY the 90% training part.
set -Eeuo pipefail
cd "$(dirname "$0")"

python diamond_data.py -df data/train_part.pkl -o data/train_part.fa
python diamond_data.py -df data/valid_data.pkl -o data/valid_data.fa

diamond makedb --in data/train_part.fa -d data/train_part      # creates data/train_part.dmnd
diamond blastp -d data/train_part.dmnd --more-sensitive -t /tmp -q data/valid_data.fa \
    --outfmt 6 qseqid sseqid bitscore -o data/valid_diamond.res

wc -l data/valid_diamond.res
