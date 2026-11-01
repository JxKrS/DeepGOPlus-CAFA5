#!/usr/bin/env python
"""
Capacity oracle for the label-embedding output head (CPU only, label only, no TensorFlow).

Question answered
-----------------
The head computes   score[i, t] = sigmoid( p_i . e_t + b_t )   with e_t FROZEN (Anc2vec or random)
and p_i a 200-d vector the network produces for protein i.

If we let p_i be ANY vector (i.e. a perfect, label-peeking feature extractor) and tune the shared
biases b_t too, what is the lowest mean BCE this head can reach on real validation labels?
No sequence model can beat that number with this head. So:

  * oracle loss  >=  your val_loss  -> the frozen rank-200 head itself is the limit (capacity).
  * oracle loss  <<  your val_loss  -> capacity is NOT the explanation; the gap is about
                                       learning from sequence features (init, scale, optimisation,
                                       geometry of the embedding that makes it hard to learn).

Also printed: the "prior floor" = loss of predicting every term's training frequency for every
protein (p_i = 0). A trained model must be clearly below it.

Caveats (read them)
-------------------
* It bounds capacity only, not learnability. p_i is free here, but in the real model it is a linear
  function of 8,192 CNN features.
* L-BFGS may stop before the true optimum. The printed oracle loss is then an UPPER bound on the
  optimum: a low value is solid evidence; a high value could still be under-optimisation (rerun with
  a larger --maxiter and see whether it keeps dropping).
* Scale of e_t is irrelevant here (p_i absorbs it), so this does NOT test the "saturated initial
  logits" hypothesis.

Run (low priority, so it does not slow the training that is running):
  OMP_NUM_THREADS=4 nice -n 19 python capacity_oracle.py --ref-loss 0.02051
"""
import os
import time

import click
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


def load_terms(path):
    df = pd.read_pickle(path)
    return [str(t) for t in df['terms'].values.flatten()]


def term_counts(annots, term_idx):
    cnt = np.zeros(len(term_idx), dtype=np.float64)
    for a in annots:
        for t in set(a):
            j = term_idx.get(t)
            if j is not None:
                cnt[j] += 1
    return cnt


def load_emb(name, terms, data_dir, rng, std_like=None):
    path = os.path.join(data_dir, 'label_emb_%s.npz' % name)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if [str(t) for t in z['terms']] != terms:
            raise ValueError('%s: term order differs from terms.pkl' % path)
        return z['emb'].astype(np.float64), path
    if name == 'random' and std_like is not None:
        e = rng.normal(0.0, std_like[0], size=(len(terms), std_like[1]))
        return e, '(generated in memory, Gaussian, std=%.4f)' % std_like[0]
    raise FileNotFoundError(path)


def fit(E, Y, b0, maxiter, tag):
    """Minimise mean BCE over free P (N x d) and free shared bias b (T)."""
    N, T = Y.shape
    d = E.shape[1]
    state = {'loss': None, 'it': 0, 't0': time.time()}

    def f(theta):
        P = theta[:N * d].reshape(N, d)
        b = theta[N * d:]
        Z = P @ E.T + b
        loss = np.mean(np.logaddexp(0.0, Z) - Y * Z)
        G = (expit(Z) - Y) / (N * T)
        gP = G @ E
        gb = G.sum(axis=0)
        state['loss'] = loss
        return loss, np.concatenate([gP.ravel(), gb])

    def cb(_xk):
        state['it'] += 1
        if state['it'] % 50 == 0:
            print('  [%s] iter %4d  loss %.6f  (%.0fs)' % (
                tag, state['it'], state['loss'], time.time() - state['t0']), flush=True)

    theta0 = np.concatenate([np.zeros(N * d), b0])
    start_loss, _ = f(theta0)
    res = minimize(f, theta0, jac=True, method='L-BFGS-B', callback=cb,
                   options={'maxiter': maxiter, 'maxcor': 20, 'gtol': 1e-12, 'ftol': 1e-14})
    return start_loss, res


@click.command()
@click.option('--data-dir', default='data', show_default=True)
@click.option('--terms-file', default='data/terms.pkl', show_default=True)
@click.option('--train-file', default='data/train_part.pkl', show_default=True,
              help='Annotations used for the bias prior (same 90% the model trained on).')
@click.option('--valid-file', default='data/valid_data.pkl', show_default=True,
              help='Proteins whose labels are fitted (same set as val_loss).')
@click.option('--emb', 'embs', multiple=True, default=('anc2vec', 'random'), show_default=True)
@click.option('--n-proteins', '-n', default=1000, show_default=True)
@click.option('--maxiter', default=300, show_default=True)
@click.option('--seed', default=0, show_default=True)
@click.option('--label-column', default='prop_annotations', show_default=True,
              help='Column used as labels. deepgoplus.py trains on prop_annotations.')
@click.option('--ref-loss', type=float, default=None,
              help='A loss to compare with, e.g. the baseline best val_loss 0.02051.')
def main(data_dir, terms_file, train_file, valid_file, embs, n_proteins, maxiter, seed, label_column,
         ref_loss):
    rng = np.random.RandomState(seed)
    terms = load_terms(terms_file)
    term_idx = {t: i for i, t in enumerate(terms)}
    T = len(terms)

    train_df = pd.read_pickle(train_file)
    cnt = term_counts(train_df[label_column].values, term_idx)
    prior = np.clip(cnt / len(train_df), 1e-6, 1 - 1e-6)
    b0 = logit(prior)
    print('terms: %d | train proteins for prior: %d' % (T, len(train_df)))
    del train_df

    valid_df = pd.read_pickle(valid_file)
    n = min(n_proteins, len(valid_df))
    sel = rng.choice(len(valid_df), n, replace=False)
    Y = np.zeros((n, T), dtype=np.float64)
    for r, i in enumerate(sel):
        for t in set(valid_df[label_column].values[i]):
            j = term_idx.get(t)
            if j is not None:
                Y[r, j] = 1.0
    del valid_df
    print('fitted proteins: %d | mean positives per protein: %.1f | positive rate: %.5f'
          % (n, Y.sum(1).mean(), Y.mean()))

    anc_std = None
    rows = []
    for name in embs:
        E, src = load_emb(name, terms, data_dir, rng, std_like=anc_std)
        if anc_std is None:
            anc_std = (float(E.std()), E.shape[1])
        print('\n== %s | dim %d | mean row norm %.2f | %s' % (
            name, E.shape[1], np.linalg.norm(E, axis=1).mean(), src), flush=True)
        t0 = time.time()
        floor, res = fit(E, Y, b0, maxiter, name)
        rows.append((name, floor, res.fun, res.nit, res.message, time.time() - t0))

    print('\n================ RESULT (mean BCE per label, same unit as Keras val_loss) ===========')
    print('prior floor (p_i = 0, bias = training frequency): %.6f' % rows[0][1])
    if ref_loss is not None:
        print('reference loss given by you:                      %.6f' % ref_loss)
    for name, floor, fun, nit, msg, secs in rows:
        print('oracle %-8s  loss %.6f  (iterations %d, %.0fs, %s)' % (
            name, fun, nit, secs, str(msg).strip()))
    print('\nHow to read it:')
    print('  oracle >= your val_loss -> frozen rank-200 head is the limit (capacity).')
    print('  oracle <<  your val_loss -> capacity is not the cause; look at learnability.')
    print('  if the message says "MAXIMUM NO. OF ITERATIONS", rerun with --maxiter 1000 and check')
    print('  whether the loss still drops: the printed value is only an upper bound of the optimum.')


if __name__ == '__main__':
    main()
