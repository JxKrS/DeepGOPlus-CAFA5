#!/usr/bin/env python
"""Export protein sequences from a split DataFrame to FASTA format for DIAMOND.

Clean-room default (CRIT-02 fix): defaults to `data/train_part.pkl` -> `data/train_part.fa`
(strictly the 90% training split, never the 100% train+validation pool).
"""

import logging
import os

import click as ck
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@ck.command()
@ck.option(
    '--data-file', '-df', default='data/train_part.pkl',
    help='Pandas DataFrame with protein sequences (default: 90% train split data/train_part.pkl)')
@ck.option(
    '--out-file', '-o', default='data/train_part.fa',
    help='Output FASTA file (default: data/train_part.fa)')
def main(data_file, out_file):
    df = pd.read_pickle(data_file)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, 'w') as f:
        for row in df.itertuples():
            f.write('>' + str(row.proteins) + '\n')
            f.write(str(row.sequences) + '\n')
    logging.info('Wrote %d FASTA records from %s to %s', len(df), data_file, out_file)


if __name__ == '__main__':
    main()
