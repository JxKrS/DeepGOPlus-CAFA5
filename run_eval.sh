set -e
python diamond_data.py -df data/train_data.pkl -o data/train_data.fa
python diamond_data.py -df data/test_data.pkl  -o data/test_data.fa

diamond makedb --in data/train_data.fa -d data/train_data
diamond blastp -d data/train_data.dmnd --more-sensitive -t /tmp \
  -q data/test_data.fa --outfmt 6 qseqid sseqid bitscore \
  -o data/test_diamond.res
wc -l data/test_diamond.res

for o in mf bp cc; do python find_alphas.py -o $o; done
cat metadata/last_release.json

for o in mf bp cc; do
  python evaluate_deepgoplus.py -o $o > results/deepgoplus_$o.txt
done
for o in mf bp cc; do
  python evaluate_diamondscore.py --ont $o > results/diamondscore_$o.txt
done