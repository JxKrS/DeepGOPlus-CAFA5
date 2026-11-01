import numpy as np
import pandas as pd
from collections import Counter
from utils import Ontology, NAMESPACES, FUNC_DICT

go = Ontology('data/go.obo', with_rels=True)
terms = pd.read_pickle('data/terms.pkl')['terms'].values.flatten()

train_all = pd.read_pickle('data/train_data.pkl')
test = pd.read_pickle('data/test_data.pkl')

# same split as load_data() in deepgoplus.py
n = len(train_all)
idx = np.arange(n)
train_n = int(n * 0.9)
np.random.seed(seed=0)
np.random.shuffle(idx)
splits = {
    'train': train_all.iloc[idx[:train_n]],
    'valid': train_all.iloc[idx[train_n:]],
    'test': test,
}
sizes = [len(v) for v in splits.values()]
print(sizes, 'total:', sum(sizes))
assert sizes == [70454, 7829, 4121], 'split did not reproduce'

rows = []
for ont in ['mf', 'bp', 'cc']:
    go_set = set(go.get_namespace_terms(NAMESPACES[ont]))
    go_set.discard(FUNC_DICT[ont])                       # drop the root term
    model_terms = {t for t in terms if t in go_set}      # terms the CNN predicts

    seen_prop, seen_raw = set(), set()                   # distinct terms before the min-count filter
    for df in splits.values():
        for a in df['prop_annotations']:
            seen_prop |= go_set.intersection(a)
        for a in df['annotations']:
            seen_raw |= go_set.intersection(a)

    row = {'ontology': ont.upper(),
           'terms_raw_in_data': len(seen_raw),
           'terms_propagated_in_data': len(seen_prop),
           'terms_kept': len(model_terms)}

    for name, df in splits.items():
        prop = [go_set.intersection(a) for a in df['prop_annotations']]
        raw = [go_set.intersection(a) for a in df['annotations']]
        row[f'{name}_proteins'] = sum(1 for s in prop if s)
        row[f'{name}_pairs_raw'] = sum(len(s) for s in raw)
        row[f'{name}_pairs_model'] = sum(len(s & model_terms) for s in prop)

    # positives per term in the TRAINING set (what the CNN actually learns from)
    cnt = Counter(t for a in splits['train']['prop_annotations'] for t in a if t in model_terms)
    per_term = np.array([cnt.get(t, 0) for t in model_terms])
    row['train_pairs_per_protein'] = row['train_pairs_model'] / row['train_proteins']
    row['train_pos_per_term_median'] = float(np.median(per_term))
    row['train_pos_per_term_min'] = int(per_term.min())
    rows.append(row)

out = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(out.T)
out.to_csv('results/data_counts_per_ontology.csv', index=False)

# cross-check against the notebook (train_terms.tsv)
notebook = {'MF': (128452, 6616), 'BP': (250805, 16858), 'CC': (157770, 2651)}
print('\nCross-check against notebook (pairs summed over the three splits):')
for r in rows:
    pairs = r['train_pairs_raw'] + r['valid_pairs_raw'] + r['test_pairs_raw']
    nb_pairs, nb_terms = notebook[r['ontology']]
    print(r['ontology'], '| raw pairs:', pairs, 'vs', nb_pairs,
          '| raw unique terms:', r['terms_raw_in_data'], 'vs', nb_terms)