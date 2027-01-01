#!/usr/bin/env python
"""Blind Validation-Only Stage 1 Frozen-Feature Hyperparameter Sweep (CRIT-01 & HIGH-02 fix).

Screens SemanticLaplacianOutput hyperparameters (`gamma` and `lap_lambda`) strictly on
`data/train_part.pkl` (90% training split) and `data/valid_data.pkl` (10% validation split).

Hard Structural Isolation & Memory-Bounded Design:
  * NEVER accepts, imports, or opens the held-out benchmark split; rejects any path starting
    with `test`.
  * Reuses a single `(n_terms, 8192)` weight/optimizer allocation across all `(gamma, lap_lambda)`
    grid points (resetting weights and Adam moments in-place), keeping RAM/VRAM constant (~600 MB)
    with zero `@tf.function` retracing even across 80+ hyperparameter combinations.
"""
import argparse
import gc
import json
import logging
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from deepgoplus import DFGenerator, build_cnn_backbone, default_params
from label_emb_head import (
    build_semantic_knn, load_label_embeddings, prior_logits, adaptive_class_weights
)
from utils import Ontology, FUNC_DICT, NAMESPACES

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def _assert_not_heldout_path(path, arg_name):
    if path is None:
        return
    base = os.path.basename(os.path.abspath(path)).lower()
    if base.startswith('test') or 'heldout' in base:
        raise ValueError(f'Forbidden held-out path passed to {arg_name}: {path}')


def compute_validation_metrics(Y_val, P_val, valid_df, terms, tr_pos, go):
    """Compute strictly validation-only BCE, root-excluded Macro/Rare AUROC, and MF/BP/CC Fmax."""
    eps = 1e-7
    P_clip = np.clip(P_val.astype(np.float64), eps, 1.0 - eps)
    val_bce = float(-np.mean(Y_val * np.log(P_clip) + (1.0 - Y_val) * np.log(1.0 - P_clip)))

    ont_masks = {}
    for ont in ['mf', 'bp', 'cc']:
        gs = go.get_namespace_terms(NAMESPACES[ont])
        gs.discard(FUNC_DICT[ont])
        ont_masks[ont] = np.array([str(t) in gs for t in terms], dtype=bool)
    non_root = ont_masks['mf'] | ont_masks['bp'] | ont_masks['cc']

    val_pos = Y_val.sum(axis=0)
    min_pos = min(5, max(1, len(Y_val) // 10))
    eval_mask = non_root & (val_pos >= min_pos) & (val_pos <= len(Y_val) - min_pos)
    rare_mask = eval_mask & (tr_pos < 100)

    def macro_auroc(m):
        cols = np.where(m)[0]
        if len(cols) == 0:
            return float('nan'), 0
        aucs = np.empty(len(cols), dtype=np.float64)
        for ii, c in enumerate(cols):
            y = Y_val[:, c]
            n1 = float(val_pos[c])
            n0 = float(len(y) - n1)
            r = rankdata(P_val[:, c])
            aucs[ii] = (r[y > 0.5].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)
        return float(np.mean(aucs)), int(len(cols))

    auc_all, n_all = macro_auroc(eval_mask)
    auc_rare, n_rare = macro_auroc(rare_mask)

    anc_map = [go.get_anchestors(str(t)) for t in terms]
    thresholds = np.linspace(0.05, 0.95, 19)
    ont_fmax = {}
    for ont in ['mf', 'bp', 'cc']:
        go_set = go.get_namespace_terms(NAMESPACES[ont])
        go_set.discard(FUNC_DICT[ont])
        truth_sets = [set(a) & go_set for a in valid_df['prop_annotations'].values]
        active_rows = [i for i, s in enumerate(truth_sets) if len(s) > 0]
        if not active_rows:
            ont_fmax[ont] = 0.0
            continue
        ont_cols = np.where(ont_masks[ont])[0]
        best_f = 0.0
        for tau in thresholds:
            p_sum, r_sum, p_cnt = 0.0, 0.0, 0
            for i in active_rows:
                hit_cols = ont_cols[P_val[i, ont_cols] >= tau]
                pred_set = set()
                for c in hit_cols:
                    pred_set |= (anc_map[c] & go_set)
                t_set = truth_sets[i]
                tp = len(t_set & pred_set)
                r_sum += tp / float(len(t_set))
                if len(pred_set) > 0:
                    p_cnt += 1
                    p_sum += tp / float(len(pred_set))
            r_avg = r_sum / float(len(active_rows))
            p_avg = (p_sum / float(p_cnt)) if p_cnt > 0 else 0.0
            f = (2.0 * p_avg * r_avg / (p_avg + r_avg)) if (p_avg + r_avg) > 0 else 0.0
            if f > best_f:
                best_f = f
        ont_fmax[ont] = float(best_f)

    return {
        'val_bce': round(val_bce, 6),
        'val_macro_auroc': round(auc_all, 5) if not math.isnan(auc_all) else None,
        'val_n_eval_terms': n_all,
        'val_rare_auroc': round(auc_rare, 5) if not math.isnan(auc_rare) else None,
        'val_n_rare_terms': n_rare,
        'val_mf_fmax': round(ont_fmax['mf'], 4),
        'val_bp_fmax': round(ont_fmax['bp'], 4),
        'val_cc_fmax': round(ont_fmax['cc'], 4),
    }


def extract_or_load_frozen_features(cache_file, train_df, valid_df, terms, batch_size,
                                    backbone_epochs, lr, seed, fp16):
    if cache_file and os.path.isfile(cache_file):
        logging.info('Loading cached frozen backbone features from %s', cache_file)
        z = np.load(cache_file, allow_pickle=False)
        return z['H_train'], z['Y_train'], z['H_val'], z['Y_val']

    tf.keras.utils.set_random_seed(seed)
    tf.keras.mixed_precision.set_global_policy('mixed_float16' if fp16 else 'float32')

    terms_dict = {str(t): i for i, t in enumerate(terms)}
    nb_classes = len(terms)
    params = default_params(lr=lr)
    b0 = prior_logits(train_df['prop_annotations'].values, terms)

    inp_hot, feat = build_cnn_backbone(params)
    out = Dense(
        nb_classes, activation='sigmoid',
        bias_initializer=tf.keras.initializers.Constant(b0.tolist()),
        dtype='float32', name='dense_out')(feat)
    full_model = Model(inputs=inp_hot, outputs=out)
    full_model.compile(optimizer=Adam(learning_rate=lr), loss='binary_crossentropy', jit_compile=False)

    tr_gen = DFGenerator(train_df, terms_dict, nb_classes, batch_size, shuffle=True, seed=seed)
    va_gen = DFGenerator(valid_df, terms_dict, nb_classes, batch_size, shuffle=False)
    logging.info('Training Dense+Prior feature extractor on %d train / %d val proteins (%d epochs)',
                 len(train_df), len(valid_df), backbone_epochs)
    full_model.fit(
        tr_gen,
        steps_per_epoch=len(tr_gen),
        validation_data=va_gen,
        validation_steps=len(va_gen),
        epochs=backbone_epochs,
        callbacks=[EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)],
        verbose=2,
    )

    feat_extractor = Model(inputs=inp_hot, outputs=feat)
    tr_eval_gen = DFGenerator(train_df, terms_dict, nb_classes, batch_size, shuffle=False)
    H_train = feat_extractor.predict(tr_eval_gen, steps=len(tr_eval_gen), verbose=0).astype(np.float32)
    Y_train = tr_eval_gen.Y_csr.toarray().astype(np.float32)

    va_gen.reset()
    H_val = feat_extractor.predict(va_gen, steps=len(va_gen), verbose=0).astype(np.float32)
    Y_val = va_gen.Y_csr.toarray().astype(np.float32)

    del full_model, feat_extractor
    tf.keras.backend.clear_session()
    gc.collect()

    if cache_file:
        os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
        np.savez(cache_file, H_train=H_train, Y_train=Y_train, H_val=H_val, Y_val=Y_val)
        logging.info('Cached frozen 8192-d features to %s', cache_file)
    return H_train, Y_train, H_val, Y_val


class ReusableFrozenHeadProbe:
    """Single-allocation frozen-feature trainer implementing exact SemanticLaplacianOutput math.

    Reuses one `W (C, D)`, `b (C,)`, and `Adam` optimizer across all `(gamma, lap_lambda, head)`
    runs with zero `@tf.function` retracing and constant memory (~600 MB).
    """

    def __init__(self, n_terms, in_dim, lr=3e-4, seed=1):
        self.n_terms = int(n_terms)
        self.in_dim = int(in_dim)
        self.seed = int(seed)
        self.W = tf.Variable(tf.zeros((self.n_terms, self.in_dim), dtype=tf.float32), name='W')
        self.b = tf.Variable(tf.zeros((self.n_terms,), dtype=tf.float32), name='b')
        self.cw = tf.Variable(tf.ones((self.n_terms, 1), dtype=tf.float32), trainable=False, name='cw')
        self.lap_lambda = tf.Variable(0.0, dtype=tf.float32, trainable=False, name='lap_lambda')
        self.opt = Adam(learning_rate=float(lr))
        self.opt.build([self.W, self.b])

        rng = np.random.RandomState(self.seed)
        limit = math.sqrt(6.0 / float(self.n_terms + self.in_dim))
        self._init_W = rng.uniform(-limit, limit, size=(self.n_terms, self.in_dim)).astype(np.float32)

        @tf.function(reduce_retracing=True)
        def _step_dense(hb, yb):
            with tf.GradientTape() as tape:
                logits = tf.matmul(hb, self.W, transpose_b=True) + self.b
                preds = tf.sigmoid(logits)
                bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(yb, preds))
            grads = tape.gradient(bce, [self.W, self.b])
            self.opt.apply_gradients(zip(grads, [self.W, self.b]))
            return bce

        @tf.function(reduce_retracing=True)
        def _step_lap(hb, yb, s_indices, s_values, s_shape):
            s_sp = tf.sparse.SparseTensor(s_indices, s_values, s_shape)
            with tf.GradientTape() as tape:
                logits = tf.matmul(hb, self.W, transpose_b=True) + self.b
                preds = tf.sigmoid(logits)
                bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(yb, preds))
                w_smooth = tf.sparse.sparse_dense_matmul(s_sp, self.W)
                lap_loss = self.lap_lambda * tf.reduce_mean(self.cw * tf.square(self.W - w_smooth))
                loss = bce + lap_loss
            grads = tape.gradient(loss, [self.W, self.b])
            self.opt.apply_gradients(zip(grads, [self.W, self.b]))
            return loss

        @tf.function(reduce_retracing=True)
        def _pred_batch(hb):
            return tf.sigmoid(tf.matmul(hb, self.W, transpose_b=True) + self.b)

        self._step_dense = _step_dense
        self._step_lap = _step_lap
        self._pred_batch = _pred_batch

    def reset_state(self, b0, cw_vec=None, lap_lambda=0.0):
        self.W.assign(self._init_W)
        self.b.assign(b0)
        if cw_vec is not None:
            self.cw.assign(np.asarray(cw_vec, dtype=np.float32).reshape(self.n_terms, 1))
        else:
            self.cw.assign(np.ones((self.n_terms, 1), dtype=np.float32))
        self.lap_lambda.assign(float(lap_lambda))
        for v in self.opt.variables:
            v.assign(tf.zeros_like(v))

    def predict(self, H, batch_size=64):
        chunks = []
        for start in range(0, len(H), batch_size):
            hb = tf.convert_to_tensor(H[start:start + batch_size], dtype=tf.float32)
            chunks.append(self._pred_batch(hb).numpy())
        return np.vstack(chunks).astype(np.float32)

    def fit_and_predict_val(self, H_train, Y_train, H_val, Y_val, b0,
                            s_sp=None, cw_vec=None, lap_lambda=0.0,
                            epochs=8, batch_size=64, patience=2):
        self.reset_state(b0=b0, cw_vec=cw_vec, lap_lambda=lap_lambda)
        rng = np.random.RandomState(self.seed)
        n_tr = len(H_train)
        best_val = float('inf')
        best_P = None
        wait = 0
        eps = 1e-7

        for _ in range(epochs):
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start:start + batch_size]
                hb = tf.convert_to_tensor(H_train[b_idx], dtype=tf.float32)
                yb = tf.convert_to_tensor(Y_train[b_idx], dtype=tf.float32)
                if s_sp is not None and lap_lambda > 0.0:
                    self._step_lap(hb, yb, s_sp.indices, s_sp.values, s_sp.dense_shape)
                else:
                    self._step_dense(hb, yb)

            P_cur = self.predict(H_val, batch_size=batch_size)
            P_clip = np.clip(P_cur.astype(np.float64), eps, 1.0 - eps)
            val_bce = float(-np.mean(Y_val * np.log(P_clip) + (1.0 - Y_val) * np.log(1.0 - P_clip)))
            if val_bce < best_val - 1e-7:
                best_val = val_bce
                best_P = P_cur
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break
        return best_P if best_P is not None else self.predict(H_val, batch_size=batch_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--go-file', default='data/go.obo')
    ap.add_argument('--train-part-file', default='data/train_part.pkl')
    ap.add_argument('--valid-data-file', default='data/valid_data.pkl')
    ap.add_argument('--terms-file', default='data/terms.pkl')
    ap.add_argument('--emb-dir', default='data')
    ap.add_argument('--heads', nargs='+', default=['anc2vec', 'text', 'cooc', 'random'])
    ap.add_argument('--gammas', nargs='+', type=float, default=[0.0, 0.5, 0.85, 1.0])
    ap.add_argument('--lambdas', nargs='+', type=float, default=[10.0, 20.0, 40.0, 50.0, 60.0])
    ap.add_argument('--topk', type=int, default=16)
    ap.add_argument('--max-train', type=int, default=10000)
    ap.add_argument('--max-valid', type=int, default=3000)
    ap.add_argument('--backbone-epochs', type=int, default=5)
    ap.add_argument('--probe-epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fp16', action='store_true', default=False)
    ap.add_argument('--no-mask-roots', action='store_true', default=False)
    ap.add_argument('--cache-file', default=None)
    ap.add_argument('--out-csv', default='results_cafa5/stage1_blind_val_sweep.csv')
    ap.add_argument('--out-json', default='results_cafa5/stage1_blind_val_sweep.json')
    args = ap.parse_args()

    for arg_name, p in [('train_part_file', args.train_part_file),
                        ('valid_data_file', args.valid_data_file),
                        ('terms_file', args.terms_file)]:
        _assert_not_heldout_path(p, arg_name)

    go = Ontology(args.go_file, with_rels=True, include_regulates=False)
    terms = [str(t) for t in pd.read_pickle(args.terms_file)['terms'].values.flatten()]
    t_idx = {t: i for i, t in enumerate(terms)}
    root_cols = [i for i, t in enumerate(terms) if t in set(FUNC_DICT.values())]
    mask_cols = None if args.no_mask_roots else root_cols

    full_train_df = pd.read_pickle(args.train_part_file).reset_index(drop=True)
    full_valid_df = pd.read_pickle(args.valid_data_file).reset_index(drop=True)
    assert not (set(full_train_df['proteins']) & set(full_valid_df['proteins'])), 'Train/val ID overlap!'
    assert not (set(full_train_df['sequences']) & set(full_valid_df['sequences'])), 'Train/val seq overlap!'

    tr_pos = np.zeros(len(terms), dtype=np.int32)
    for ann in full_train_df['prop_annotations'].values:
        for t in set(ann):
            j = t_idx.get(t)
            if j is not None:
                tr_pos[j] += 1
    b0 = prior_logits(full_train_df['prop_annotations'].values, terms)
    cw_by_gamma = {
        float(g): adaptive_class_weights(full_train_df['prop_annotations'].values, terms, power=g)
        for g in args.gammas
    }

    train_sub = (full_train_df.sample(n=args.max_train, random_state=args.seed).reset_index(drop=True)
                 if args.max_train and len(full_train_df) > args.max_train else full_train_df)
    valid_sub = (full_valid_df.sample(n=args.max_valid, random_state=args.seed).reset_index(drop=True)
                 if args.max_valid and len(full_valid_df) > args.max_valid else full_valid_df)
    del full_train_df, full_valid_df
    gc.collect()

    H_train, Y_train, H_val, Y_val = extract_or_load_frozen_features(
        args.cache_file, train_sub, valid_sub, terms,
        batch_size=args.batch_size, backbone_epochs=args.backbone_epochs,
        lr=args.lr, seed=args.seed, fp16=args.fp16
    )

    tf.keras.mixed_precision.set_global_policy('float32')
    probe = ReusableFrozenHeadProbe(len(terms), H_train.shape[1], lr=args.lr, seed=args.seed)
    records = []

    # 1. Dense+Prior frozen-feature reference on validation split ONLY
    P_val_dense = probe.fit_and_predict_val(
        H_train, Y_train, H_val, Y_val, b0=b0,
        s_sp=None, cw_vec=None, lap_lambda=0.0,
        epochs=args.probe_epochs, batch_size=args.batch_size,
    )
    rec_dense = {'head': 'dense_prior', 'gamma': None, 'lap_lambda': 0.0}
    rec_dense.update(compute_validation_metrics(Y_val, P_val_dense, valid_sub, terms, tr_pos, go))
    records.append(rec_dense)
    logging.info('Dense+Prior Val Reference: %s', rec_dense)

    # 2. Precompute kNN graphs once per embedding head, then sweep gamma x lap_lambda with constant memory
    head_graphs = {}
    for h in args.heads:
        p = os.path.join(args.emb_dir, f'label_emb_{h}.npz')
        if os.path.isfile(p):
            emb = load_label_embeddings(p, terms, normalize=False)
            head_graphs[h] = build_semantic_knn(emb, topk=args.topk, mask_cols=mask_cols)
        else:
            logging.warning('Skipping head %s (embedding file not found at %s)', h, p)

    for gamma in args.gammas:
        cw = cw_by_gamma[float(gamma)]
        for lap_lambda in args.lambdas:
            for h, s_sp in head_graphs.items():
                P_val = probe.fit_and_predict_val(
                    H_train, Y_train, H_val, Y_val, b0=b0,
                    s_sp=s_sp, cw_vec=cw, lap_lambda=lap_lambda,
                    epochs=args.probe_epochs, batch_size=args.batch_size,
                )
                rec = {'head': h, 'gamma': float(gamma), 'lap_lambda': float(lap_lambda)}
                rec.update(compute_validation_metrics(Y_val, P_val, valid_sub, terms, tr_pos, go))
                records.append(rec)
                logging.info('Head=%s gamma=%.2f lambda=%.1f -> val_bce=%.5f macro_auc=%s rare_auc=%s mf_fmax=%.4f',
                             h, gamma, lap_lambda, rec['val_bce'],
                             rec['val_macro_auroc'], rec['val_rare_auroc'], rec['val_mf_fmax'])

    df_out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)

    sem_df = df_out[~df_out['head'].isin(['dense_prior', 'random'])].copy()
    selected = None
    if len(sem_df) > 0:
        grp = sem_df.groupby(['gamma', 'lap_lambda'], as_index=False).agg({
            'val_bce': 'mean',
            'val_macro_auroc': 'mean',
            'val_rare_auroc': 'mean',
            'val_mf_fmax': 'mean',
            'val_bp_fmax': 'mean',
            'val_cc_fmax': 'mean',
        })
        grp['composite_rank'] = (
            grp['val_bce'].rank(ascending=True)
            + grp['val_macro_auroc'].rank(ascending=False)
            + grp['val_rare_auroc'].rank(ascending=False)
            + grp['val_mf_fmax'].rank(ascending=False)
        )
        best_row = grp.sort_values(['composite_rank', 'val_bce']).iloc[0].to_dict()
        selected = {
            'selected_gamma': float(best_row['gamma']),
            'selected_lap_lambda': float(best_row['lap_lambda']),
            'selection_split': 'valid_data.pkl (100% blind to held-out benchmark)',
            'mean_semantic_metrics': best_row,
        }

    summary = {
        'protocol': 'Stage 1 Frozen-Feature Blind Validation Sweep',
        'heldout_benchmark_accessed': False,
        'n_train_subsample': len(train_sub),
        'n_valid_subsample': len(valid_sub),
        'mask_roots': not args.no_mask_roots,
        'selected_hyperparameters': selected,
        'records': records,
    }
    with open(args.out_json, 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, indent=2)
    logging.info('Saved blind Stage 1 validation sweep to %s and %s', args.out_csv, args.out_json)


if __name__ == '__main__':
    main()
