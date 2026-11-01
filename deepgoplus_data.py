#!/usr/bin/env python
"""Select GO terms and write the training DataFrame.

Modified from the original DeepGOPlus script for CAFA 5:
  * NO random train/test split: the test set is built separately from the
    CAFA 5 ground truth (cafa5_to_pandas.py test). All training proteins go
    to train_data.pkl; deepgoplus.py still makes its own 90/10 train/validation split.
  * Terms are chosen from training proteins only and saved sorted, so the
    output is reproducible (the original used set iteration order).
"""

import logging
from collections import Counter

import click as ck
import pandas as pd

from utils import Ontology

logging.basicConfig(
    level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@ck.command()
@ck.option(
    '--go-file', '-gf', default='data/go.obo',
    help='Gene Ontology file in OBO Format')
@ck.option(
    '--data-file', '-ndf', default='data/swissprot.pkl',
    help='Training DataFrame, generated with cafa5_to_pandas.py train')
@ck.option(
    '--out-terms-file', '-otf', default='data/terms.pkl',
    help='Result file with a list of terms for prediction task')
@ck.option(
    '--train-data-file', '-trdf', default='data/train_data.pkl',
    help='Result file with all training proteins')
@ck.option(
    '--min-count', '-mc', default=50,
    help='Minimum number of annotated proteins')
def main(go_file, data_file, out_terms_file, train_data_file, min_count):
    go = Ontology(go_file, with_rels=True)
    logging.info('GO loaded')

    df = pd.read_pickle(data_file)
    logging.info('Training proteins: %d', len(df))

    cnt = Counter()
    for annots in df['prop_annotations']:
        for term in annots:
            cnt[term] += 1

    terms = sorted(t for t, c in cnt.items() if c >= min_count)
    logging.info('Distinct propagated terms: %d; kept (>= %d proteins): %d',
                 len(cnt), min_count, len(terms))

    per_ns = Counter()
    for t in terms:
        try:
            per_ns[go.get_namespace(t)] += 1
        except KeyError:
            per_ns['unknown'] += 1
    for ns, n in sorted(per_ns.items()):
        logging.info('  %s: %d terms', ns, n)

    pd.DataFrame({'terms': terms}).to_pickle(out_terms_file)
    df.to_pickle(train_data_file)
    logging.info('Saved %d terms to %s and %d proteins to %s',
                 len(terms), out_terms_file, len(df), train_data_file)


if __name__ == '__main__':
    main()
