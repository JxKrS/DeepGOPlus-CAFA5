#!/usr/bin/env python
"""GO-term CO-OCCURRENCE embedding: which GO terms are annotated to the same protein.

  train_part.pkl (90% training proteins only)  ->  term x term co-occurrence counts
  -> PPMI (positive pointwise mutual information) -> truncated SVD to 200-d
  -> data/label_emb_cooc.npz  (same format as label_emb_anc2vec.npz / label_emb_text.npz,
     so   --head cooc   works like   --head anc2vec)

Run in env deepgoplus-cafa5 (numpy, scipy, pandas, scikit-learn), from the project folder:
    python cooc_embed.py

Choices (all printed and stored in the output file; log them as thesis decisions):
  * data       only the 90% training part (default data/train_part.pkl, column prop_annotations):
               no validation or test protein is used.
  * counts     C[i,j] = number of training proteins annotated with both i and j; diagonal removed.
  * PPMI       max(0, log( C_ij * N / (n_i * n_j) )), n_i = number of proteins with term i,
               N = number of proteins (Levy & Goldberg 2015, 'Neural word embedding as implicit
               matrix factorization'; Levy, Goldberg & Dagan 2015 for the SVD variant).
  * SVD        E = U * S^p, p = 0.5 by default (Levy et al. 2015 found p = 0.5 robust).
  * KNOWN CONFOUND: prop_annotations already contain all ancestors, so a child and its parents
               ALWAYS co-occur. The embedding therefore partly re-encodes the hierarchy. It is
               reported, not removed.
"""
import argparse
import logging
import re
import sys

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
SENTINEL_DIAG_TERMS = ['GO:0016301', 'GO:0005515', 'GO:0003677', 'GO:0006955', 'GO:0005634']


def read_obo(path):
    """id -> (name, namespace) for every [Term] stanza (alt_ids mapped to the primary term)."""
    info, alt = {}, {}
    cur = None
    in_term = False
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('['):
            in_term = line == '[Term]'
            cur = None
            continue
        if not in_term:
            continue
        if line.startswith('id: '):
            cur = line[4:].strip()
            info[cur] = ['', '']
        elif cur and line.startswith('name: '):
            info[cur][0] = line[6:].strip()
        elif cur and line.startswith('namespace: '):
            info[cur][1] = line[11:].strip()
        elif cur and line.startswith('alt_id: '):
            alt[line[8:].strip()] = cur
    for a, p in alt.items():
        info.setdefault(a, info[p])
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-file', default='data/train_part.pkl')
    ap.add_argument('--terms-file', default='data/terms.pkl')
    ap.add_argument('--go-file', default='data/go.obo', help='only used for the printed diagnostics')
    ap.add_argument('--out', default='data/label_emb_cooc.npz')
    ap.add_argument('--dim', type=int, default=200)
    ap.add_argument('--power', type=float, default=0.5, help='E = U * S**power')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import pandas as pd
    import scipy.sparse as sp
    from sklearn.utils.extmath import randomized_svd

    model_terms = [str(t) for t in np.asarray(pd.read_pickle(args.terms_file)['terms'].values).ravel()]
    col = {t: i for i, t in enumerate(model_terms)}
    df = pd.read_pickle(args.train_file)
    if 'prop_annotations' not in df.columns:
        sys.exit('%s has no column prop_annotations (columns: %s)' % (args.train_file, list(df.columns)))
    n_prot = len(df)
    logging.info('%d training proteins, %d label terms', n_prot, len(model_terms))

    rows, cols = [], []
    for r, anns in enumerate(df['prop_annotations'].values):
        for t in set(anns):
            j = col.get(t)
            if j is not None:
                rows.append(r)
                cols.append(j)
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_prot, len(model_terms)))
    n_i = np.asarray(X.sum(0)).ravel().astype(np.float64)
    logging.info('annotations per protein: mean %.1f | terms with 0 training proteins: %d | min count of the rest: %d',
                 len(rows) / n_prot, int((n_i == 0).sum()), int(n_i[n_i > 0].min()))

    C = (X.T @ X).toarray().astype(np.float64)            # 6748 x 6748 is ~360 MB as float64: fine
    np.fill_diagonal(C, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log(C * n_prot / np.outer(n_i, n_i))
    pmi[~np.isfinite(pmi)] = 0.0                           # C = 0 gives -inf; zero-count terms give nan
    ppmi = np.maximum(pmi, 0.0)
    del pmi, C
    logging.info('PPMI: %.1f%% of entries are non-zero', 100.0 * float((ppmi > 0).mean()))

    U, S, _ = randomized_svd(ppmi, n_components=args.dim, n_iter=7, random_state=args.seed)
    E = (U * (S ** args.power)).astype(np.float32)
    if E.shape != (len(model_terms), args.dim) or not np.isfinite(E).all():
        sys.exit('bad embedding matrix %s' % (E.shape,))
    # randomized SVD of the symmetric PPMI matrix: share of squared Frobenius norm kept
    kept = float((S ** 2).sum() / (ppmi ** 2).sum())
    zero_rows = int((np.linalg.norm(E, axis=1) < 1e-9).sum())

    # ---- double-checks printed for the thesis log
    norms = np.linalg.norm(E, axis=1)
    mean_vec = E.mean(0)
    Un = E / np.maximum(norms[:, None], 1e-9)
    mean_dir = mean_vec / max(np.linalg.norm(mean_vec), 1e-9)
    print('\nrows %d | dim %d | mean row norm %.3f | norm of mean vector %.3f | mean cosine to mean direction %.3f'
          % (len(E), E.shape[1], norms.mean(), np.linalg.norm(mean_vec), float((Un @ mean_dir).mean())))
    print('(Anc2vec: 4.32 | 1.08 | 0.257.  random: 4.13 | 0.05 | 0.012.  text: 2.22 | 0.548 | 0.257)')
    print('share of PPMI energy kept by %d components: %.3f | all-zero rows: %d (must be 0 for unit-length rows)'
          % (args.dim, kept, zero_rows))
    if zero_rows:
        print('!!! %d rows are all zero: --normalize-embeddings would divide by ~0 for them. Do not train yet; '
              'send me this output.' % zero_rows)
    sim = Un @ Un.T
    np.fill_diagonal(sim, -np.inf)
    try:
        info = read_obo(args.go_file)
    except OSError:
        info = {}
    if info:
        ns = np.array([info.get(t, ['', '?'])[1] for t in model_terms])
        names = [info.get(t, [t, ''])[0] for t in model_terms]
        nn = sim.argmax(1)
        frac = np.array([(ns == k).mean() for k in set(ns)])
        print('nearest neighbour (cosine) is in the same sub-ontology: %.3f   (chance level %.3f)'
              % (float((ns[nn] == ns).mean()), float((frac ** 2).sum())))
        pos = {t: i for i, t in enumerate(model_terms)}
        for g in SENTINEL_DIAG_TERMS:
            if g in pos:
                top = np.argsort(-sim[pos[g]])[:5]
                print('  %s %-26s -> %s' % (g, names[pos[g]][:26], '; '.join(names[j][:30] for j in top)))
        print('Judge the neighbours yourself: terms that are annotated to the same proteins should be '
              'biologically related (and many will be parents/children: see the KNOWN CONFOUND above).\n')

    np.savez(args.out, terms=np.array(model_terms), emb=E, kind='cooc', source=args.train_file,
             n_proteins=n_prot, weighting='ppmi', dim=args.dim, power=args.power, svd_energy=kept)
    logging.info('saved %s %s', args.out, E.shape)


if __name__ == '__main__':
    main()
