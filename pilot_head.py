#!/usr/bin/env python
"""Short pilot: does an output head learn at all?  (one head per call, see run_pilot.sh)

Trains the head on a fraction of the training part for a few epochs, with exactly the
DeepGOPlus settings (same model code, Adam 3e-4, batch size 16 ...), and records

  * the prior floor: loss of predicting every term's training frequency (p_i = 0 baseline)
  * the validation loss BEFORE training and how saturated the predictions are
  * the training loss in windows of --log-every steps (shows stalls and oscillation)
  * the per-epoch train / validation loss

Nothing here touches data/model*.h5, data/predictions*.pkl or the test set.
Results go to pilot/<label>/<head>/ (result.json, history.csv, step_loss.csv).
"""
import importlib.util
import json
import logging
import math
import os
import sys
import time

import click as ck
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import Callback, CSVLogger

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def load_dgp():
    # deepgoplus.py cannot be imported by name (the deepgoplus/ folder shadows it),
    # so load it from its path. Refuse if importing could start a training run.
    src = open('deepgoplus.py').read()
    if "__name__ == '__main__'" not in src and '__name__ == "__main__"' not in src:
        sys.exit('deepgoplus.py has no __main__ guard: importing it might start training. Aborting.')
    spec = importlib.util.spec_from_file_location('dgp_module', 'deepgoplus.py')
    dgp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dgp)
    return dgp


def term_counts(df, terms_dict):
    c = np.zeros(len(terms_dict), dtype=np.float64)
    for annots in df['prop_annotations'].values:
        for t in set(annots):
            j = terms_dict.get(t)
            if j is not None:
                c[j] += 1
    return c


def prior_floor(train_counts, n_train, valid_counts, n_valid):
    """Mean binary cross-entropy (Keras clipping 1e-7) of 'predict each term's training
    frequency for every protein', on the given validation proteins."""
    p = np.clip(train_counts / n_train, 1e-7, 1 - 1e-7)
    total = (valid_counts * -np.log(p) + (n_valid - valid_counts) * -np.log1p(-p)).sum()
    return float(total / (n_valid * len(p)))


class StepLoss(Callback):
    """Training loss in windows of `every` steps (Keras reports a running mean per epoch;
    the window value is recovered from consecutive running means)."""

    def __init__(self, every, path):
        super().__init__()
        self.every, self.path, self.rows = every, path, []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch, self.prev_n, self.prev_avg = epoch + 1, 0, 0.0

    def on_train_batch_end(self, batch, logs=None):
        n = batch + 1
        if n % self.every == 0:
            avg = float(logs['loss'])
            window = (avg * n - self.prev_avg * self.prev_n) / (n - self.prev_n)
            self.rows.append((self.epoch, n, avg, window))
            self.prev_n, self.prev_avg = n, avg

    def on_train_end(self, logs=None):
        pd.DataFrame(self.rows, columns=['epoch', 'step', 'running_mean_loss', 'window_loss']
                     ).to_csv(self.path, index=False)


def pred_stats(model, gen, n_batches=4):
    xs = [gen[i][0] for i in range(min(n_batches, len(gen)))]
    p = model.predict(np.concatenate(xs), verbose=0)
    return {'mean_pred': float(p.mean()),
            'frac_pred_above_0.99': float((p > 0.99).mean()),
            'frac_pred_below_0.01': float((p < 0.01).mean())}


@ck.command()
@ck.option('--head', type=ck.Choice(['dense', 'anc2vec', 'random', 'text', 'cooc']), required=True)
@ck.option('--label', default='step0', help='Name of this pilot setting, e.g. step0, step1_norm')
@ck.option('--out-root', default='pilot')
@ck.option('--train-data-file', default='data/train_data.pkl')
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--label-emb-file', default=None)
@ck.option('--train-fraction', default=0.1, show_default=True)
@ck.option('--valid-fraction', default=0.25, show_default=True)
@ck.option('--epochs', default=3, show_default=True)
@ck.option('--batch-size', default=16, show_default=True)
@ck.option('--seed', default=1, show_default=True)
@ck.option('--device', default='gpu:0')
@ck.option('--log-every', default=100, show_default=True)
@ck.option('--normalize-embeddings', is_flag=True)
@ck.option('--bias-init', type=ck.Choice(['zeros', 'prior']), default='zeros')
def main(head, label, out_root, train_data_file, terms_file, label_emb_file, train_fraction,
         valid_fraction, epochs, batch_size, seed, device, log_every,
         normalize_embeddings, bias_init):
    dgp = load_dgp()
    tf.keras.utils.set_random_seed(seed)
    out_dir = os.path.join(out_root, label, head)
    os.makedirs(out_dir, exist_ok=True)

    terms = pd.read_pickle(terms_file)['terms'].values.flatten()
    terms_dict = {v: i for i, v in enumerate(terms)}
    nb_classes = len(terms)
    train_df, valid_df = dgp.load_data(train_data_file, terms, 0.9)   # the real split
    sub_train = train_df.iloc[:max(1, int(len(train_df) * train_fraction))]
    sub_valid = valid_df.iloc[:max(1, int(len(valid_df) * valid_fraction))]

    # double-check on the label column: the loss is computed on prop_annotations
    n_prop = float(np.mean([sum(t in terms_dict for t in set(a)) for a in sub_valid['prop_annotations'].values]))
    train_counts = term_counts(train_df, terms_dict)
    floor = prior_floor(train_counts, len(train_df), term_counts(sub_valid, terms_dict), len(sub_valid))
    logging.info('train subset %d of %d | valid subset %d of %d | label terms per protein (prop_annotations): %.1f',
                 len(sub_train), len(train_df), len(sub_valid), len(valid_df), n_prop)
    logging.info('PRIOR FLOOR on this validation subset: %.5f', floor)

    params = dgp.default_params()
    dgp.add_head_params(params, head, label_emb_file, terms, train_df, False,
                        normalize_embeddings, bias_init)

    t0 = time.time()
    with tf.device('/' + device):
        model = dgp.create_model(nb_classes, params)
        train_gen = dgp.DFGenerator(sub_train, terms_dict, nb_classes, batch_size)
        valid_gen = dgp.DFGenerator(sub_valid, terms_dict, nb_classes, batch_size)
        train_steps = int(math.ceil(len(sub_train) / batch_size))
        valid_steps = int(math.ceil(len(sub_valid) / batch_size))

        init_val = float(model.evaluate(valid_gen, steps=valid_steps, verbose=0))
        stats0 = pred_stats(model, valid_gen)
        logging.info('BEFORE training: val_loss %.5f | %s', init_val, stats0)

        step_cb = StepLoss(log_every, os.path.join(out_dir, 'step_loss.csv'))
        model.fit(train_gen, steps_per_epoch=train_steps, epochs=epochs,
                  validation_data=valid_gen, validation_steps=valid_steps,
                  max_queue_size=batch_size, workers=12,
                  callbacks=[CSVLogger(os.path.join(out_dir, 'history.csv')), step_cb],
                  verbose=2)
        stats1 = pred_stats(model, valid_gen)

    hist = pd.read_csv(os.path.join(out_dir, 'history.csv'))
    result = {
        'head': head, 'label': label, 'normalize_embeddings': normalize_embeddings,
        'bias_init': bias_init, 'seed': seed, 'batch_size': batch_size, 'epochs': epochs,
        'n_train': len(sub_train), 'n_valid': len(sub_valid), 'steps_per_epoch': train_steps,
        'terms_per_protein': n_prop, 'prior_floor': floor, 'val_loss_before_training': init_val,
        'preds_before_training': stats0, 'preds_after_training': stats1,
        'train_loss': [float(x) for x in hist['loss']],
        'val_loss': [float(x) for x in hist['val_loss']],
        'minutes': (time.time() - t0) / 60.0,
    }
    with open(os.path.join(out_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2)
    logging.info('RESULT %s/%s: train loss %s | val loss %s | prior floor %.5f | %.1f min',
                 label, head, [round(x, 5) for x in result['train_loss']],
                 [round(x, 5) for x in result['val_loss']], floor, result['minutes'])


if __name__ == '__main__':
    main()
