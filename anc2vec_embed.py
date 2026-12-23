#!/usr/bin/env python
"""Anc2Vec GO-term embeddings for the clean-room thesis pipeline (strict 2-relation closure).

Clean-room remediation (MED-01, LOW-01):
  * Traverses strictly `is_a` and `part_of` parent relations ONLY by default (`STRICT_RELATIONS`),
    matching GO Consortium True-Path rules and official CAFA5 ontology closure.
  * Provides deterministic subcommands:
      train    GO file -> embeddings of ALL live GO terms (data/anc2vec_all.npz)
      align    align `anc2vec_all.npz` by GO:xxxxxxx ID to `data/terms.pkl` (anc2vec or random)
      random   generate standalone matched-scale Gaussian(0, std) control aligned to `data/terms.pkl`
      shuffle  row-permute `data/label_emb_anc2vec.npz` (seed=0) -> `data/label_emb_anc2vec_shuffled_seed0.npz`
      check    sanity statistics of an embedding file
"""
import hashlib
import importlib.util
import logging
import os
import time
from functools import lru_cache

import click as ck
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

STRICT_RELATIONS = ['is_a', 'part_of']
DIAGNOSTIC_5_RELATIONS = ['is_a', 'part_of', 'regulates', 'negatively_regulates', 'positively_regulates']
NS_CODE = {'biological_process': 0, 'cellular_component': 1, 'molecular_function': 2}
# Empirical element-wise std of 200-d Anc2Vec embeddings (~4.131 / sqrt(200) = 0.29209)
DEFAULT_RANDOM_STD = 0.29209


def load_onto_module(anc2vec_dir):
    path = os.path.join(anc2vec_dir, 'anc2vec', 'train', 'onto.py')
    if not os.path.isfile(path):
        raise SystemExit('Cannot find %s.' % path)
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


def build_samples(go, onto, include_regulates=False):
    """Return terms (vocabulary), sample term indices, padded ancestor indices, namespaces."""
    rels = DIAGNOSTIC_5_RELATIONS if include_regulates else STRICT_RELATIONS
    terms = sorted(set(go.ont.keys()))
    index = {t: i for i, t in enumerate(terms)}
    roots = {onto.BIOLOGICAL_PROCESS, onto.CELLULAR_COMPONENT, onto.MOLECULAR_FUNCTION}

    def parents(t):
        obj = go.ont[t]
        out = set()
        for rel in rels:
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
    logging.info('vocabulary %d terms, %d training samples, up to %d ancestors per term (relations=%s)',
                 len(terms), len(sample_terms), a_max, ','.join(rels))
    return (terms, np.array(sample_terms, dtype=np.int32), anc_pad, anc_valid,
            np.array(ns, dtype=np.int32))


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
        h = tf.gather(self.emb.kernel, idx)
        logp_a = tf.nn.log_softmax(self.head_anc(h))
        sel = tf.gather(logp_a, anc_pad, batch_dims=1)
        loss_a = -tf.reduce_sum(sel * anc_valid) / tf.reduce_sum(anc_valid)
        logp_n = tf.nn.log_softmax(self.head_ns(h))
        loss_n = -tf.reduce_mean(tf.gather(logp_n, ns[:, None], batch_dims=1))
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
            grads = [tf.convert_to_tensor(g) for g in grads]
            self.opt.apply_gradients(zip(grads, self.variables))
            return loss, la, ln, lr_
        return step

    def embeddings(self):
        return self.emb.kernel.numpy().copy()


def run_training(go_file, anc2vec_dir, dim, batch_sz, epochs, seed, out_file, include_regulates=False):
    onto = load_onto_module(anc2vec_dir)
    go = onto.Ontology(go_file, with_rels=True, include_alt_ids=False,
                       include_regulates=include_regulates)
    terms, s_idx, anc_pad, anc_valid, ns = build_samples(go, onto, include_regulates=include_regulates)
    n = len(s_idx)

    trainer = Anc2vecTrainer(len(terms), dim, seed=seed)
    step = trainer.make_step()
    rng = np.random.RandomState(seed)
    best, best_epoch, best_emb, t0 = np.inf, 0, None, time.time()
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
    rels_used = DIAGNOSTIC_5_RELATIONS if include_regulates else STRICT_RELATIONS
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez(out_file, terms=np.array(terms), emb=best_emb.astype(np.float32),
             best_epoch=best_epoch, best_loss=best, dim=dim, epochs=epochs, seed=seed,
             relations=np.array(rels_used), go_md5=md5(go_file))
    logging.info('Saved %d x %d embeddings (best epoch %d, loss %.4f, relations=%s) to %s',
                 best_emb.shape[0], best_emb.shape[1], best_epoch, best, rels_used, out_file)


def run_align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed, out_file):
    import pandas as pd
    z = np.load(emb_file, allow_pickle=False)
    all_terms, emb = [str(t) for t in z['terms']], z['emb']
    row = {t: i for i, t in enumerate(all_terms)}

    model_terms = [str(t) for t in pd.read_pickle(terms_file)['terms'].values.flatten()]

    onto = load_onto_module(anc2vec_dir)
    go_alt = onto.Ontology(go_file, with_rels=True, include_alt_ids=True, include_regulates=False)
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
        raise SystemExit('%d model terms have no embedding (e.g. %s).' % (len(missing), missing[:5]))
    if alt_used:
        logging.warning('%d model terms are alternative IDs, mapped to primary term (e.g. %s)',
                        len(alt_used), alt_used[:3])
    E = emb[[row[t] for t in resolved]].astype(np.float32)

    if kind == 'random':
        rng = np.random.RandomState(seed)
        std = float(emb.std())
        E = rng.normal(0.0, std, size=E.shape).astype(np.float32)
        logging.info('RANDOM control: Gaussian(0, %.5f), seed %d (matched to anc2vec)', std, seed)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez(out_file, terms=np.array(model_terms), emb=E, kind=kind)
    logging.info('Saved %s embeddings %s for %d model terms to %s (row norm mean %.3f)',
                 kind, E.shape, len(model_terms), out_file, float(np.linalg.norm(E, axis=1).mean()))


def run_random_standalone(terms_file, dim, std, seed, out_file):
    import pandas as pd
    model_terms = [str(t) for t in pd.read_pickle(terms_file)['terms'].values.flatten()]
    rng = np.random.RandomState(seed)
    E = rng.normal(0.0, float(std), size=(len(model_terms), int(dim))).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez(out_file, terms=np.array(model_terms), emb=E, kind='random', seed=int(seed), std=float(std))
    logging.info('Saved standalone RANDOM control %s (std=%.5f, seed=%d, mean row norm=%.3f) to %s',
                 E.shape, std, seed, float(np.linalg.norm(E, axis=1).mean()), out_file)


def run_shuffle(in_file, seed, out_file):
    z = np.load(in_file, allow_pickle=False)
    model_terms = np.array([str(t) for t in z['terms']])
    E = z['emb'].astype(np.float32)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(model_terms))
    E_shuf = E[perm].copy()
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez(out_file, terms=model_terms, emb=E_shuf, kind='anc2vec_shuffled',
             seed=int(seed), perm=perm.astype(np.int32))
    logging.info('Saved row-permuted shuffled embeddings %s (seed=%d) to %s',
                 E_shuf.shape, seed, out_file)


def run_check(emb_file, go_file, anc2vec_dir, n_terms, seed):
    onto = load_onto_module(anc2vec_dir)
    go = onto.Ontology(go_file, with_rels=True, include_alt_ids=False, include_regulates=False)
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
        cos_rand.append(float(np.mean(unit[rng.choice(len(terms), min(200, len(terms)))] @ v)))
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


@ck.group()
def cli():
    pass


@cli.command()
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo')
@ck.option('--dim', default=200, type=int)
@ck.option('--batch-size', default=64, type=int)
@ck.option('--epochs', default=100, type=int)
@ck.option('--seed', default=1234, type=int)
@ck.option('--out-file', default='data/anc2vec_all.npz')
@ck.option('--include-regulates', is_flag=True, default=False,
           help='Diagnostic opt-in only: traverse regulatory edges (default False = strict is_a+part_of)')
def train(go_file, anc2vec_dir, dim, batch_size, epochs, seed, out_file, include_regulates):
    run_training(go_file, anc2vec_dir, dim, batch_size, epochs, seed, out_file,
                 include_regulates=include_regulates)


@cli.command()
@ck.option('--emb-file', default='data/anc2vec_all.npz')
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo')
@ck.option('--kind', type=ck.Choice(['anc2vec', 'random']), default='anc2vec')
@ck.option('--seed', default=0, type=int)
@ck.option('--out-file', default=None)
def align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed, out_file):
    run_align(emb_file, terms_file, go_file, anc2vec_dir, kind, seed,
              out_file or 'data/label_emb_%s.npz' % kind)


@cli.command()
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--dim', default=200, type=int)
@ck.option('--std', default=DEFAULT_RANDOM_STD, type=float)
@ck.option('--seed', default=0, type=int)
@ck.option('--out-file', default='data/label_emb_random.npz')
def random(terms_file, dim, std, seed, out_file):
    run_random_standalone(terms_file, dim, std, seed, out_file)


@cli.command()
@ck.option('--in-file', default='data/label_emb_anc2vec.npz')
@ck.option('--seed', default=0, type=int)
@ck.option('--out-file', default='data/label_emb_anc2vec_shuffled_seed0.npz')
def shuffle(in_file, seed, out_file):
    run_shuffle(in_file, seed, out_file)


@cli.command()
@ck.option('--emb-file', default='data/anc2vec_all.npz')
@ck.option('--go-file', default='data/go.obo')
@ck.option('--anc2vec-dir', default='anc2vec_repo')
@ck.option('--n-terms', default=1500, type=int)
@ck.option('--seed', default=0, type=int)
def check(emb_file, go_file, anc2vec_dir, n_terms, seed):
    run_check(emb_file, go_file, anc2vec_dir, n_terms, seed)


if __name__ == '__main__':
    cli()
