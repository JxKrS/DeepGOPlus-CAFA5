#!/usr/bin/env python
"""Anc2vec GO-term embeddings for the thesis pipeline (memory-light re-implementation).

Why not call anc2vec.train.fit() directly?  Its input pipeline shuffles with a
buffer of "vocabulary size" and every buffered sample holds three dense
one-hot vectors of that length (about 44,000 floats each).  For a full GO file
that is roughly 23 GB of RAM, far more than a 16 GB laptop has.  This script
trains the SAME model with the SAME objective, but keeps the targets as index
lists and expands them to dense vectors one batch at a time.

What is identical to the authors' code (https://github.com/aedera/anc2vec, MIT):
  * vocabulary = sorted non-obsolete GO terms, alternative IDs not included
  * ontology parsing and parent relations (is_a, part_of, regulates,
    negatively/positively_regulates, occurs_in, ends_during, happens_during)
  * training samples = every term except the three roots
  * architecture: one-hot -> Dense(dim, no bias) "embedding" -> three softmax
    heads (ancestors / namespace / reconstruction), Glorot-uniform init seed 1234
  * loss = ancestors term + namespace term + reconstruction term (weights 1)
  * Adam (default learning rate), batch 64, 100 epochs, keep the epoch with the
    lowest training loss

Deliberate differences (none should change the result beyond numerical noise):
  * log-softmax instead of log(softmax): numerically safer
  * the set of ancestors is computed by a memoised closure (same set as the
    authors' path enumeration, but fast); a term is always its own ancestor
  * the "embedding" layer is a row lookup, which equals one-hot @ kernel

Subcommands:
  train  GO file -> embeddings of ALL GO terms (data/anc2vec_all.npz)
  align  pick the rows for the terms of terms.pkl (anc2vec or random control)
  check  sanity statistics of an embedding file (cosine to ancestors, neighbours)
"""
import hashlib
import importlib.util
import logging
import os
import sys
import time
from functools import lru_cache

import click as ck
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

RELATIONS = ['is_a', 'part_of', 'regulates', 'negatively_regulates',
             'positively_regulates', 'occurs_in', 'ends_during', 'happens_during']
NS_CODE = {'biological_process': 0, 'cellular_component': 1, 'molecular_function': 2}


# ----------------------------------------------------------------------------
# ontology (authors' parser, loaded from the cloned repo by file path)
# ----------------------------------------------------------------------------
def load_onto_module(anc2vec_dir):
    path = os.path.join(anc2vec_dir, 'anc2vec', 'train', 'onto.py')
    if not os.path.isfile(path):
        raise SystemExit('Cannot find %s. Clone https://github.com/aedera/anc2vec and pass '
                         '--anc2vec-dir <clone folder>.' % path)
    spec = importlib.util.spec_from_file_location('anc2vec_onto', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_samples(go, onto):
    """Return terms (vocabulary), sample term indices, padded ancestor indices, namespaces."""
    terms = sorted(set(go.ont.keys()))
    index = {t: i for i, t in enumerate(terms)}
    roots = {onto.BIOLOGICAL_PROCESS, onto.CELLULAR_COMPONENT, onto.MOLECULAR_FUNCTION}

    def parents(t):
        obj = go.ont[t]
        out = set()
        for rel in RELATIONS:
            out |= set(obj[rel])
        return [p for p in out if p in go.ont]

    @lru_cache(maxsize=None)
    def ancestors(t):
        out = {t}
        for p in parents(t):
            out |= ancestors(p)
        return frozenset(out)

    sample_terms, anc_lists, ns = [], [], []
    for t in terms:
        if t in roots:
            continue
        sample_terms.append(index[t])
        anc_lists.append(sorted(index[a] for a in ancestors(t)))
        ns.append(NS_CODE[go.ont[t]['namespace']])
    a_max = max(len(a) for a in anc_lists)
    anc_pad = np.zeros((len(anc_lists), a_max), dtype=np.int32)
    anc_valid = np.zeros((len(anc_lists), a_max), dtype=np.float32)
    for i, a in enumerate(anc_lists):
        anc_pad[i, :len(a)] = a
        anc_valid[i, :len(a)] = 1.0
    logging.info('vocabulary %d terms, %d training samples, up to %d ancestors per term',
                 len(terms), len(sample_terms), a_max)
    return (terms, np.array(sample_terms, dtype=np.int32), anc_pad, anc_valid,
            np.array(ns, dtype=np.int32))


# ----------------------------------------------------------------------------
# model + loss (equivalent to anc2vec.train.models.Embedder)
# ----------------------------------------------------------------------------
class Anc2vecTrainer:
    def __init__(self, vocab_sz, dim, seed=1234, lr=1e-3):
        import tensorflow as tf
        self.tf = tf
        init = lambda: tf.keras.initializers.GlorotUniform(seed=seed)
        self.emb = tf.keras.layers.Dense(dim, use_bias=False, kernel_initializer=init(), name='embedding')
        self.emb.build((None, vocab_sz))
        self.head_anc = tf.keras.layers.Dense(vocab_sz, kernel_initializer=init())
        self.head_anc.build((None, dim))
        self.head_ns = tf.keras.layers.Dense(3, kernel_initializer=init())
        self.head_ns.build((None, dim))
        self.head_rec = tf.keras.layers.Dense(vocab_sz, kernel_initializer=init())
        self.head_rec.build((None, dim))
        self.variables = (self.emb.trainable_variables + self.head_anc.trainable_variables +
                          self.head_ns.trainable_variables + self.head_rec.trainable_variables)
        self.opt = tf.keras.optimizers.Adam(learning_rate=lr)

    def losses(self, idx, anc_pad, anc_valid, ns):
        tf = self.tf
        h = tf.gather(self.emb.kernel, idx)                    # == one_hot(idx) @ kernel
        # ancestors: mean log-probability over all (sample, ancestor) pairs of the batch
        logp_a = tf.nn.log_softmax(self.head_anc(h))
        sel = tf.gather(logp_a, anc_pad, batch_dims=1)
        loss_a = -tf.reduce_sum(sel * anc_valid) / tf.reduce_sum(anc_valid)
        # namespace: categorical cross-entropy
        logp_n = tf.nn.log_softmax(self.head_ns(h))
        loss_n = -tf.reduce_mean(tf.gather(logp_n, ns[:, None], batch_dims=1))
        # reconstruction of the input term
        logp_r = tf.nn.log_softmax(self.head_rec(h))
        loss_r = -tf.reduce_mean(tf.gather(logp_r, idx[:, None], batch_dims=1))
        return loss_a, loss_n, loss_r

    def make_step(self):
        tf = self.tf

        @tf.function(reduce_retracing=True)
        def step(idx, anc_pad, anc_valid, ns):
            with tf.GradientTape() as tape:
                la, ln, lr_ = self.losses(idx, anc_pad, anc_valid, ns)
                loss = la + ln + lr_
            grads = tape.gradient(loss, self.variables)
            grads = [tf.convert_to_tensor(g) for g in grads]   # IndexedSlices -> dense (same as one-hot Dense)
            self.opt.apply_gradients(zip(grads, self.variables))
            return loss, la, ln, lr_
        return step

    def embeddings(self):
        return self.emb.kernel.numpy().copy()


def run_training(go_file, anc2vec_dir, dim, batch_sz, epochs, seed, out_file):
    onto = load_onto_module(anc2vec_dir)
    go = onto.Ontology(go_file, with_rels=True, include_alt_ids=False)
    terms, s_idx, anc_pad, anc_valid, ns = build_samples(go, onto)
    n = len(s_idx)

    trainer = Anc2vecTrainer(len(terms), dim, seed=seed)
    step = trainer.make_step()
    rng = np.random.RandomState(seed)
    best, best_emb, t0 = np.inf, None, time.time()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        tot = np.zeros(4)
        nb = 0
        for start in range(0, n, batch_sz):
            b = order[start:start + batch_sz]
            out = step(s_idx[b], anc_pad[b], anc_valid[b], ns[b])
            tot += np.array([float(x) for x in out])
            nb += 1
        tot /= nb
        if tot[0] < best:
            best, best_epoch, best_emb = tot[0], epoch, trainer.embeddings()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logging.info('epoch %3d/%d  loss %.4f (anc %.4f, ns %.4f, rec %.4f)  best %.4f @%d  %.0fs',
                         epoch, epochs, tot[0], tot[1], tot[2], tot[3], best, best_epoch,
                         time.time() - t0)
    np.savez(out_file, terms=np.array(terms), emb=best_emb.astype(np.float32),
             best_epoch=best_epoch, best_loss=best, dim=dim, epochs=epochs, seed=seed,
             go_md5=md5(go_file))
    logging.info('Saved %d x %d embeddings (best epoch %d, loss %.4f) to %s',
                 best_emb.shape[0], best_emb.shape[1], best_epoch, best, out_file)


# ----------------------------------------------------------------------------
# alignment with the terms the DeepGOPlus model predicts
# ----------------------------------------------------------------------------
def run_align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed, out_file):
    import pandas as pd
    z = np.load(emb_file, allow_pickle=False)
    all_terms, emb = [str(t) for t in z['terms']], z['emb']
    row = {t: i for i, t in enumerate(all_terms)}

    model_terms = [str(t) for t in pd.read_pickle(terms_file)['terms'].values.flatten()]

    # alternative IDs (e.g. GO:0000001 merged into another term) -> primary ID
    onto = load_onto_module(anc2vec_dir)
    go_alt = onto.Ontology(go_file, with_rels=True, include_alt_ids=True)
    resolved, alt_used, missing = [], [], []
    for t in model_terms:
        if t in row:
            resolved.append(t)
        elif t in go_alt.ont and go_alt.ont[t]['id'] in row:
            resolved.append(go_alt.ont[t]['id'])
            alt_used.append(t)
        else:
            missing.append(t)
    if missing:
        raise SystemExit('%d model terms have no embedding (e.g. %s). Is the GO file the same one '
                         'used to build terms.pkl?' % (len(missing), missing[:5]))
    if alt_used:
        logging.warning('%d model terms are alternative IDs, mapped to their primary term (e.g. %s)',
                        len(alt_used), alt_used[:3])
    if len(set(resolved)) != len(resolved):
        logging.warning('%d model terms share an embedding after alt-ID mapping',
                        len(resolved) - len(set(resolved)))
    E = emb[[row[t] for t in resolved]].astype(np.float32)

    if kind == 'random':
        rng = np.random.RandomState(seed)
        E = rng.normal(0.0, float(emb.std()), size=E.shape).astype(np.float32)
        logging.info('RANDOM control: Gaussian(0, %.4f), seed %d (same shape and scale as anc2vec)',
                     float(emb.std()), seed)
    np.savez(out_file, terms=np.array(model_terms), emb=E, kind=kind)
    logging.info('Saved %s embeddings %s for %d model terms to %s (row norm mean %.3f)',
                 kind, E.shape, len(model_terms), out_file, float(np.linalg.norm(E, axis=1).mean()))


# ----------------------------------------------------------------------------
# sanity statistics
# ----------------------------------------------------------------------------
def run_check(emb_file, go_file, anc2vec_dir, n_terms, seed):
    onto = load_onto_module(anc2vec_dir)
    go = onto.Ontology(go_file, with_rels=True, include_alt_ids=False)
    z = np.load(emb_file, allow_pickle=False)
    terms, emb = [str(t) for t in z['terms']], z['emb']
    row = {t: i for i, t in enumerate(terms)}
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    rng = np.random.RandomState(seed)
    roots = {onto.BIOLOGICAL_PROCESS, onto.CELLULAR_COMPONENT, onto.MOLECULAR_FUNCTION}
    cand = [t for t in terms if t in go.ont and t not in roots]
    pick = rng.choice(len(cand), size=min(n_terms, len(cand)), replace=False)

    cos_anc, cos_rand, purity = [], [], []
    for i in pick:
        t = cand[i]
        anc = {x for br in go.get_ancestors(t) for x in br} - {t} - roots
        anc = [a for a in anc if a in row]
        v = unit[row[t]]
        if anc:
            cos_anc.append(float(np.mean(unit[[row[a] for a in anc]] @ v)))
        cos_rand.append(float(np.mean(unit[rng.choice(len(terms), 200)] @ v)))
        sims = unit @ v
        sims[row[t]] = -2
        nn = np.argsort(-sims)[:10]
        ns_t = go.ont[t]['namespace']
        purity.append(np.mean([go.ont[terms[j]]['namespace'] == ns_t for j in nn if terms[j] in go.ont]))
    print('terms checked                         : %d' % len(pick))
    print('mean cosine to own ancestors          : %.3f' % np.mean(cos_anc))
    print('mean cosine to random terms           : %.3f' % np.mean(cos_rand))
    print('10-NN with the same namespace         : %.3f' % np.mean(purity))
    print('mean row norm                         : %.3f' % np.linalg.norm(emb, axis=1).mean())


# ----------------------------------------------------------------------------
@ck.group()
def cli():
    pass


@cli.command()
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo', help='Clone of github.com/aedera/anc2vec')
@ck.option('--dim', default=200)
@ck.option('--batch-size', default=64)
@ck.option('--epochs', default=100)
@ck.option('--seed', default=1234)
@ck.option('--out-file', default='data/anc2vec_all.npz')
def train(go_file, anc2vec_dir, dim, batch_size, epochs, seed, out_file):
    run_training(go_file, anc2vec_dir, dim, batch_size, epochs, seed, out_file)


@cli.command()
@ck.option('--emb-file', default='data/anc2vec_all.npz')
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo')
@ck.option('--kind', type=ck.Choice(['anc2vec', 'random']), default='anc2vec')
@ck.option('--seed', default=0, help='only used for --kind random')
@ck.option('--out-file', default=None)
def align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed, out_file):
    run_align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed,
              out_file or 'data/label_emb_%s.npz' % kind)


@cli.command()
@ck.option('--emb-file', default='data/anc2vec_all.npz')
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo')
@ck.option('--n-terms', default=1500)
@ck.option('--seed', default=0)
def check(emb_file, go_file, anc2vec_dir, n_terms, seed):
    run_check(emb_file, go_file, anc2vec_dir, n_terms, seed)


if __name__ == '__main__':
    cli()
