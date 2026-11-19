#!/usr/bin/env python
"""Collect the evaluate_deepgoplus.py outputs into one comparison table.

Reads results_cafa5/<name>_<ont>.txt files (lines "Fmax:", "Smin:", "AUPR:"),
prints a Markdown table (best value per column in bold) and saves a CSV.
Rows whose files do not exist yet are skipped, so it works at every stage.
"""
import os
import re

import click as ck
import pandas as pd

ROWS = [
    ('Diamond-only',                 'diamond_only_{o}.txt'),
    ('DeepGOPlus dense, CNN-only',   'cnn_only_{o}.txt'),
    ('DeepGOPlus dense, hybrid',     'deepgoplus_{o}.txt'),
    ('DeepGOPlus dense+prior (matched), CNN-only', 'dense_prior_cnn_only_{o}.txt'),
    ('DeepGOPlus dense+prior (matched), hybrid',   'dense_prior_hybrid_{o}.txt'),
    # fixed SemanticLaplacian heads (--head-mode laplacian --lap-lambda 50 --bias-init prior)
    ('Random SemLap50, CNN-only',    'random_lap50_prior_cnn_only_{o}.txt'),
    ('Random SemLap50, hybrid',      'random_lap50_prior_hybrid_{o}.txt'),
    ('Anc2vec SemLap50, CNN-only',   'anc2vec_lap50_prior_cnn_only_{o}.txt'),
    ('Anc2vec SemLap50, hybrid',     'anc2vec_lap50_prior_hybrid_{o}.txt'),
    ('Text SemLap50, CNN-only',      'text_lap50_prior_cnn_only_{o}.txt'),
    ('Text SemLap50, hybrid',        'text_lap50_prior_hybrid_{o}.txt'),
    ('Cooc SemLap50, CNN-only',      'cooc_lap50_prior_cnn_only_{o}.txt'),
    ('Cooc SemLap50, hybrid',        'cooc_lap50_prior_hybrid_{o}.txt'),
    # legacy low-rank subspace heads (--normalize-embeddings --bias-init prior), written by eval_head.sh
    ('Random head, CNN-only',        'random_norm_prior_cnn_only_{o}.txt'),
    ('Random head, hybrid',          'random_norm_prior_hybrid_{o}.txt'),
    ('Anc2vec head, CNN-only',       'anc2vec_norm_prior_cnn_only_{o}.txt'),
    ('Anc2vec head, hybrid',         'anc2vec_norm_prior_hybrid_{o}.txt'),
    ('Text head, CNN-only',          'text_norm_prior_cnn_only_{o}.txt'),
    ('Text head, hybrid',            'text_norm_prior_hybrid_{o}.txt'),
    ('Cooc head, CNN-only',          'cooc_norm_prior_cnn_only_{o}.txt'),
    ('Cooc head, hybrid',            'cooc_norm_prior_hybrid_{o}.txt'),
    # first runs with the old settings (zero bias, raw rows); rows are skipped if the file does not exist
    ('Anc2vec head v0, CNN-only',    'anc2vec_cnn_only_{o}.txt'),
    ('Anc2vec head v0, hybrid',      'anc2vec_hybrid_{o}.txt'),
    ('Random head v0, CNN-only',     'random_cnn_only_{o}.txt'),
    ('Random head v0, hybrid',       'random_hybrid_{o}.txt'),
]
ONTS = ['mf', 'bp', 'cc']
METRICS = [('Fmax', True), ('Smin', False), ('AUPR', True)]   # (name, higher is better)


def read_metrics(path):
    if not os.path.isfile(path):
        return None
    text = open(path).read()
    out = {}
    for name, _ in METRICS:
        m = re.search(r'^%s:\s*([0-9.]+)' % name, text, re.M)
        if not m:
            return None
        out[name] = float(m.group(1))
    return out


@ck.command()
@ck.option('--dir', 'folder', default='results_cafa5')
@ck.option('--out-csv', default='results_cafa5/comparison.csv')
def main(folder, out_csv):
    data = {}
    for label, pattern in ROWS:
        row = {}
        for o in ONTS:
            m = read_metrics(os.path.join(folder, pattern.format(o=o)))
            for name, _ in METRICS:
                row[(o.upper(), name)] = None if m is None else m[name]
        if any(v is not None for v in row.values()):
            data[label] = row
    if not data:
        raise SystemExit('No result files found in %s' % folder)
    df = pd.DataFrame(data).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.to_csv(out_csv)

    best = {}
    for col in df.columns:
        higher = dict(METRICS)[col[1]]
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
                txt = ('%.3f' % v) if col[1] != 'Smin' else ('%.2f' % v)
                cells.append('**%s**' % txt if best[col] is not None and v == best[col] else txt)
        print('| %s | %s |' % (label, ' | '.join(cells)))
    print('\nBold = best value in the column (Fmax and AUPR: higher; Smin: lower). Saved %s' % out_csv)


if __name__ == '__main__':
    main()
