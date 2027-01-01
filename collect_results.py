#!/usr/bin/env python
"""Collect `evaluate_deepgoplus.py` outputs (`wFmax`, `Fmax`, `Smin`, `AUPR`, `wAUPR`) into one CSV."""
import glob
import os
import re

import click as ck
import pandas as pd

CANONICAL_ROWS = [
    ('DIAMOND-Only',                         'diamond_only_{o}.txt'),
    ('Dense (Baseline), CNN-only',           'dense_cnn_only_{o}.txt'),
    ('Dense (Baseline), hybrid',             'dense_hybrid_{o}.txt'),
    ('DeepGOPlus dense, CNN-only',           'cnn_only_{o}.txt'),
    ('DeepGOPlus dense, hybrid',             'deepgoplus_{o}.txt'),
    ('Dense+Prior, CNN-only',                'dense_prior_cnn_only_{o}.txt'),
    ('Dense+Prior, hybrid',                  'dense_prior_hybrid_{o}.txt'),
    ('Random Subspace, CNN-only',            'random_norm_prior_cnn_only_{o}.txt'),
    ('Random Subspace, hybrid',              'random_norm_prior_hybrid_{o}.txt'),
    ('Anc2Vec Subspace, CNN-only',           'anc2vec_norm_prior_cnn_only_{o}.txt'),
    ('Anc2Vec Subspace, hybrid',             'anc2vec_norm_prior_hybrid_{o}.txt'),
    ('Text Subspace, CNN-only',              'text_norm_prior_cnn_only_{o}.txt'),
    ('Text Subspace, hybrid',                'text_norm_prior_hybrid_{o}.txt'),
    ('Cooc Subspace, CNN-only',              'cooc_norm_prior_cnn_only_{o}.txt'),
    ('Cooc Subspace, hybrid',                'cooc_norm_prior_hybrid_{o}.txt'),
    ('Random SemLap50, CNN-only',            'random_lap50_prior_cnn_only_{o}.txt'),
    ('Random SemLap50, hybrid',              'random_lap50_prior_hybrid_{o}.txt'),
    ('Anc2Vec SemLap50, CNN-only',           'anc2vec_lap50_prior_cnn_only_{o}.txt'),
    ('Anc2Vec SemLap50, hybrid',             'anc2vec_lap50_prior_hybrid_{o}.txt'),
    ('Text SemLap50, CNN-only',              'text_lap50_prior_cnn_only_{o}.txt'),
    ('Text SemLap50, hybrid',                'text_lap50_prior_hybrid_{o}.txt'),
    ('Cooc SemLap50, CNN-only',              'cooc_lap50_prior_cnn_only_{o}.txt'),
    ('Cooc SemLap50, hybrid',                'cooc_lap50_prior_hybrid_{o}.txt'),
    ('Shuffled Anc2Vec SemLap50, CNN-only',  'anc2vec_shuffled_lap50_prior_cnn_only_{o}.txt'),
    ('Shuffled Anc2Vec SemLap50, hybrid',    'anc2vec_shuffled_lap50_prior_hybrid_{o}.txt'),
]
ONTS = ['mf', 'bp', 'cc']
METRICS = [
    ('wFmax', True, False),
    ('Fmax', True, True),
    ('Smin', False, True),
    ('AUPR', True, True),
    ('wAUPR', True, False),
]


def read_metrics(path):
    if not os.path.isfile(path):
        return None
    text = open(path, encoding='utf-8').read()
    out = {}
    for name, _, required in METRICS:
        m = re.search(r'^%s:\s*([0-9.]+)' % re.escape(name), text, re.M)
        if m:
            out[name] = float(m.group(1))
        elif required:
            return None
    return out


def discover_extra_rows(folder, known_patterns):
    known_files = {pat.format(o=o) for _, pat in known_patterns for o in ONTS}
    extras = []
    seen_prefixes = set()
    for p in sorted(glob.glob(os.path.join(folder, '*_mf.txt'))):
        bn = os.path.basename(p)
        if bn in known_files:
            continue
        prefix = bn[:-len('_mf.txt')]
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            label = prefix.replace('_cnn_only', ', CNN-only').replace('_hybrid', ', hybrid')
            extras.append((label, f'{prefix}_{{o}}.txt'))
    return extras


@ck.command()
@ck.option('--dir', 'folder', default='results_cafa5')
@ck.option('--out-csv', default='results_cafa5/comparison.csv')
def main(folder, out_csv):
    rows_spec = list(CANONICAL_ROWS) + discover_extra_rows(folder, CANONICAL_ROWS)
    data = {}
    present_metric_names = []
    for label, pattern in rows_spec:
        row = {}
        for o in ONTS:
            m = read_metrics(os.path.join(folder, pattern.format(o=o)))
            for name, _, _ in METRICS:
                val = None if (m is None or name not in m) else m[name]
                row[(o.upper(), name)] = val
                if val is not None and name not in present_metric_names:
                    present_metric_names.append(name)
        if any(v is not None for v in row.values()):
            data[label] = row
    if not data:
        raise SystemExit('No result files found in %s' % folder)

    kept_cols = [(o.upper(), name) for o in ONTS for name, _, _ in METRICS if name in present_metric_names]
    df = pd.DataFrame(data).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df = df[kept_cols]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df.to_csv(out_csv)

    metric_dir = {name: higher for name, higher, _ in METRICS}
    best = {}
    for col in df.columns:
        higher = metric_dir[col[1]]
        s = df[col].dropna()
        best[col] = (s.max() if higher else s.min()) if len(s) else None

    header = '| Model | ' + ' | '.join('%s %s' % c for c in df.columns) + ' |'
    sep = '|---|' + '---|' * len(df.columns)
    print(header)
    print(sep)
    for label, row in df.iterrows():
        cells = []
        for col in df.columns:
            v = row[col]
            if pd.isna(v):
                cells.append('-')
            else:
                txt = '%.3f' % v
                cells.append('**%s**' % txt if best[col] is not None and v == best[col] else txt)
        print('| %s | %s |' % (label, ' | '.join(cells)))
    print('\nSaved %s' % out_csv)


if __name__ == '__main__':
    main()
