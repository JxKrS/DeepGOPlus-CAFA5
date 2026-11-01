#!/usr/bin/env python
"""Re-create the exact train/validation split used by deepgoplus.py (load_data)
and save both parts, so Diamond scores and alphas can be computed on the
validation proteins without touching the CAFA 5 test set.

The split code below is copied from load_data() in deepgoplus.py:
    np.random.seed(0); np.random.shuffle(arange(n)); first 90% = train.
"""
import logging

import click as ck
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@ck.command()
@ck.option('--data-file', default='data/train_data.pkl')
@ck.option('--split', default=0.9)
@ck.option('--train-out', default='data/train_part.pkl')
@ck.option('--valid-out', default='data/valid_data.pkl')
@ck.option('--expect-train', default=None, type=int,
           help='Training size from the training log (e.g. 128021); aborts if different')
@ck.option('--expect-valid', default=None, type=int,
           help='Validation size from the training log (e.g. 14225); aborts if different')
def main(data_file, split, train_out, valid_out, expect_train, expect_valid):
    df = pd.read_pickle(data_file)
    n = len(df)
    index = np.arange(n)
    train_n = int(n * split)
    np.random.seed(seed=0)
    np.random.shuffle(index)
    train_df = df.iloc[index[:train_n]]
    valid_df = df.iloc[index[train_n:]]
    logging.info('total %d -> train part %d, validation %d', n, len(train_df), len(valid_df))

    if expect_train is not None and len(train_df) != expect_train:
        raise SystemExit('Train size %d != expected %d' % (len(train_df), expect_train))
    if expect_valid is not None and len(valid_df) != expect_valid:
        raise SystemExit('Valid size %d != expected %d' % (len(valid_df), expect_valid))
    assert not (set(train_df['proteins']) & set(valid_df['proteins'])), 'train/valid overlap by ID'

    for name, d in [('train part', train_df), ('validation', valid_df)]:
        logging.info('%s: top organisms %s | mean length %.0f | mean #terms %.1f', name,
                     d['orgs'].value_counts(normalize=True).head(3).round(3).to_dict(),
                     d['sequences'].str.len().mean(), d['prop_annotations'].map(len).mean())

    train_df.to_pickle(train_out)
    valid_df.to_pickle(valid_out)
    logging.info('Saved %s and %s', train_out, valid_out)


if __name__ == '__main__':
    main()
