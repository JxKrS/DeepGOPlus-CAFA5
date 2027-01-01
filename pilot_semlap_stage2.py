#!/usr/bin/env python
"""Blind Validation-Only Stage 2 End-to-End Pilot Confirmation (CRIT-01 & HIGH-02 fix).

Trains end-to-end 1D-CNN + head variants (`dense_prior`, `random`, `anc2vec`, `text`, `cooc`)
on a controlled subset of `data/train_part.pkl` and evaluates strictly on `data/valid_data.pkl`
to verify end-to-end optimization stability and confirm Stage 1's blind validation choice of
(`gamma`, `lap_lambda`) before full Stage 2 GPU runs.

Hard Structural Isolation Guarantee:
  * Zero imports, options, or file reads touching any held-out benchmark split.
  * Rejects any input path whose basename starts with `test`.
"""
import argparse
import gc
import json
import logging
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

from deepgoplus import DFGenerator, create_model, default_params, add_head_params
from sweep_semlap_stage1 import _assert_not_heldout_path, compute_validation_metrics
from utils import Ontology, FUNC_DICT

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--go-file', default='data/go.obo')
    ap.add_argument('--train-part-file', default='data/train_part.pkl')
    ap.add_argument('--valid-data-file', default='data/valid_data.pkl')
    ap.add_argument('--terms-file', default='data/terms.pkl')
    ap.add_argument('--emb-dir', default='data')
    ap.add_argument('--heads', nargs='+', default=['dense_prior', 'random', 'anc2vec', 'text', 'cooc'])
    ap.add_argument('--gamma', type=float, default=0.85)
    ap.add_argument('--lap-lambda', type=float, default=50.0)
    ap.add_argument('--topk', type=int, default=16)
    ap.add_argument('--train-fraction', type=float, default=0.10)
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--max-valid', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fp16', action='store_true', default=False)
    ap.add_argument('--no-mask-roots', action='store_true', default=False)
    ap.add_argument('--out-csv', default='results_cafa5/stage2_blind_val_pilot.csv')
    ap.add_argument('--out-json', default='results_cafa5/stage2_blind_val_pilot.json')
    args = ap.parse_args()

    for arg_name, p in [('train_part_file', args.train_part_file),
                        ('valid_data_file', args.valid_data_file),
                        ('terms_file', args.terms_file)]:
        _assert_not_heldout_path(p, arg_name)

    if args.fp16:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    else:
        tf.keras.mixed_precision.set_global_policy('float32')

    go = Ontology(args.go_file, with_rels=True, include_regulates=False)
    terms = [str(t) for t in pd.read_pickle(args.terms_file)['terms'].values.flatten()]
    terms_dict = {t: i for i, t in enumerate(terms)}
    root_cols = [i for i, t in enumerate(terms) if t in set(FUNC_DICT.values())]

    full_train_df = pd.read_pickle(args.train_part_file).reset_index(drop=True)
    full_valid_df = pd.read_pickle(args.valid_data_file).reset_index(drop=True)
    assert not (set(full_train_df['proteins']) & set(full_valid_df['proteins'])), 'Train/val ID overlap!'
    assert not (set(full_train_df['sequences']) & set(full_valid_df['sequences'])), 'Train/val seq overlap!'

    tr_pos = np.zeros(len(terms), dtype=np.int32)
    for ann in full_train_df['prop_annotations'].values:
        for t in set(ann):
            j = terms_dict.get(t)
            if j is not None:
                tr_pos[j] += 1

    if args.max_train > 0 and len(full_train_df) > args.max_train:
        train_df = full_train_df.sample(n=args.max_train, random_state=args.seed).reset_index(drop=True)
    elif 0.0 < args.train_fraction < 1.0:
        n_sub = max(args.batch_size, int(round(len(full_train_df) * args.train_fraction)))
        train_df = full_train_df.sample(n=n_sub, random_state=args.seed).reset_index(drop=True)
    else:
        train_df = full_train_df

    if args.max_valid > 0 and len(full_valid_df) > args.max_valid:
        valid_df = full_valid_df.sample(n=args.max_valid, random_state=args.seed).reset_index(drop=True)
    else:
        valid_df = full_valid_df

    va_gen = DFGenerator(valid_df, terms_dict, len(terms), args.batch_size, shuffle=False)
    Y_val = va_gen.Y_csr.toarray().astype(np.float32)

    records = []
    for h in args.heads:
        tf.keras.utils.set_random_seed(args.seed)
        params = default_params(lr=args.lr)
        if h == 'dense_prior':
            add_head_params(params, 'dense', None, terms, full_train_df,
                            trainable=False, normalize=False, bias_init='prior',
                            head_mode='laplacian', lap_lambda=0.0, lap_topk=args.topk,
                            gamma=args.gamma)
        else:
            emb_path = os.path.join(args.emb_dir, f'label_emb_{h}.npz')
            if not os.path.isfile(emb_path):
                logging.warning('Skipping pilot head %s (missing %s)', h, emb_path)
                continue
            add_head_params(params, h, emb_path, terms, full_train_df,
                            trainable=False, normalize=False, bias_init='prior',
                            head_mode='laplacian', lap_lambda=args.lap_lambda,
                            lap_topk=args.topk, gamma=args.gamma)
            if not args.no_mask_roots:
                params['lap_mask_cols'] = root_cols

        model = create_model(len(terms), params)
        tr_gen = DFGenerator(train_df, terms_dict, len(terms), args.batch_size,
                             shuffle=True, seed=args.seed)
        va_gen.reset()
        hist = model.fit(
            tr_gen,
            steps_per_epoch=len(tr_gen),
            validation_data=va_gen,
            validation_steps=len(va_gen),
            epochs=args.epochs,
            callbacks=[EarlyStopping(monitor='val_loss', patience=args.patience,
                                     restore_best_weights=True)],
            verbose=2,
        )
        va_gen.reset()
        P_val = model.predict(va_gen, steps=len(va_gen), verbose=0).astype(np.float32)
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        rec = {
            'head': h,
            'gamma': float(args.gamma),
            'lap_lambda': 0.0 if h == 'dense_prior' else float(args.lap_lambda),
            'best_fit_val_loss': round(float(min(hist.history['val_loss'])), 6),
            'epochs_ran': len(hist.history['val_loss']),
        }
        rec.update(compute_validation_metrics(Y_val, P_val, valid_df, terms, tr_pos, go))
        records.append(rec)
        logging.info('Stage 2 Pilot [%s]: %s', h, rec)

    df_out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)
    with open(args.out_json, 'w', encoding='utf-8') as fp:
        json.dump({
            'protocol': 'Stage 2 End-to-End Blind Validation Pilot',
            'heldout_benchmark_accessed': False,
            'n_train_pilot': len(train_df),
            'n_valid_pilot': len(valid_df),
            'gamma': float(args.gamma),
            'lap_lambda': float(args.lap_lambda),
            'mask_roots': not args.no_mask_roots,
            'records': records,
        }, fp, indent=2)
    logging.info('Saved blind Stage 2 validation pilot to %s and %s', args.out_csv, args.out_json)


if __name__ == '__main__':
    main()
