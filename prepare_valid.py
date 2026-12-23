#!/usr/bin/env python
"""Create canonical sequence-deduplicated 90/10 train/validation splits (CRIT-02 fix).

Groups all proteins in `data/train_data.pkl` by exact amino acid sequence before shuffling
whole sequence groups deterministically (`seed=0`), guaranteeing:
  * 0 overlapping protein IDs between `train_part.pkl` and `valid_data.pkl`
  * 0 shared exact amino acid sequences between `train_part.pkl` and `valid_data.pkl`
"""
import logging
from collections import defaultdict

import click as ck
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def split_by_sequence_groups(df, split=0.9, seed=0):
    """Split a protein DataFrame into (train_df, valid_df) by whole exact-sequence groups."""
    n = len(df)
    target_train_n = int(n * split)

    seq_to_rows = defaultdict(list)
    for idx, seq in enumerate(df['sequences'].values):
        seq_to_rows[str(seq)].append(idx)

    # Sort unique sequences before seeded permutation so grouping is 100% hash-seed independent
    unique_seqs = sorted(seq_to_rows.keys())
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(unique_seqs))

    train_idx, valid_idx = [], []
    for g_pos in perm:
        grp = seq_to_rows[unique_seqs[g_pos]]
        if len(train_idx) < target_train_n:
            # Assign group to train if it brings count closer to (or not past) target_train_n
            if (len(train_idx) + len(grp) <= target_train_n or
                    abs((len(train_idx) + len(grp)) - target_train_n) <= abs(len(train_idx) - target_train_n)):
                train_idx.extend(grp)
            else:
                valid_idx.extend(grp)
        else:
            valid_idx.extend(grp)

    # Deterministically shuffle row order inside each split so duplicate-sequence clusters are not contiguous
    train_idx = rng.permutation(np.array(train_idx, dtype=np.int64))
    valid_idx = rng.permutation(np.array(valid_idx, dtype=np.int64))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    valid_df = df.iloc[valid_idx].reset_index(drop=True)

    assert len(train_df) + len(valid_df) == n, 'Split lost/duplicated rows!'
    assert not (set(train_df['proteins']) & set(valid_df['proteins'])), 'Train/valid overlap by protein ID!'
    assert not (set(train_df['sequences']) & set(valid_df['sequences'])), 'Train/valid overlap by exact sequence!'
    return train_df, valid_df


@ck.command()
@ck.option('--data-file', default='data/train_data.pkl')
@ck.option('--split', default=0.9, type=float)
@ck.option('--seed', default=0, type=int)
@ck.option('--train-out', default='data/train_part.pkl')
@ck.option('--valid-out', default='data/valid_data.pkl')
@ck.option('--expect-train', default=None, type=int)
@ck.option('--expect-valid', default=None, type=int)
def main(data_file, split, seed, train_out, valid_out, expect_train, expect_valid):
    df = pd.read_pickle(data_file)
    n_unique_seqs = df['sequences'].nunique()
    logging.info('Loaded %d proteins (%d unique exact sequences) from %s',
                 len(df), n_unique_seqs, data_file)

    train_df, valid_df = split_by_sequence_groups(df, split=split, seed=seed)
    logging.info('Sequence-grouped split (seed=%d): total %d -> train_part %d (%d unique seqs), '
                 'valid_data %d (%d unique seqs), shared exact seqs = 0',
                 seed, len(df), len(train_df), train_df['sequences'].nunique(),
                 len(valid_df), valid_df['sequences'].nunique())

    if expect_train is not None and len(train_df) != expect_train:
        raise SystemExit('Train size %d != expected %d' % (len(train_df), expect_train))
    if expect_valid is not None and len(valid_df) != expect_valid:
        raise SystemExit('Valid size %d != expected %d' % (len(valid_df), expect_valid))

    for name, d in [('train part', train_df), ('validation', valid_df)]:
        logging.info('%s: top organisms %s | mean length %.0f | mean #terms %.1f', name,
                     d['orgs'].value_counts(normalize=True).head(3).round(3).to_dict(),
                     d['sequences'].str.len().mean(), d['prop_annotations'].map(len).mean())

    train_df.to_pickle(train_out)
    valid_df.to_pickle(valid_out)
    logging.info('Saved %s (%d) and %s (%d)', train_out, len(train_df), valid_out, len(valid_df))


if __name__ == '__main__':
    main()
