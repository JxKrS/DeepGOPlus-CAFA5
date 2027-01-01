#!/usr/bin/env python
"""Select target GO vocabulary strictly from the 90% training split (MED-03 & MED-01 fix).

Clean-room guarantees:
  * Filters `data/terms.pkl` (terms with >= min_count positives, default 50) strictly on
    `data/train_part.pkl` (90% training split ONLY — never `train_data.pkl` which includes validation).
  * Uses strict 2-relation GO ontology (`is_a` + `part_of` ONLY) for namespace accounting.
  * Never overwrites `data/train_data.pkl`.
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
    '--data-file', '-ndf', default='data/train_part.pkl',
    help='90% Training DataFrame (data/train_part.pkl); validation proteins must NOT be included')
@ck.option(
    '--out-terms-file', '-otf', default='data/terms.pkl',
    help='Result file with sorted list of target GO terms')
@ck.option(
    '--min-count', '-mc', default=50, type=int,
    help='Minimum number of annotated 90%-train proteins per kept GO term')
def main(go_file, data_file, out_terms_file, min_count):
    go = Ontology(go_file, with_rels=True, include_regulates=False)
    logging.info('GO loaded (strict 2-relation is_a + part_of)')

    df = pd.read_pickle(data_file)
    logging.info('90%% Training split proteins (%s): %d', data_file, len(df))

    cnt = Counter()
    for annots in df['prop_annotations']:
        for term in set(annots):
            cnt[term] += 1

    terms = sorted(t for t, c in cnt.items() if c >= min_count)
    logging.info('Distinct propagated terms in 90%% train: %d; kept (>= %d proteins): %d',
                 len(cnt), min_count, len(terms))

    per_ns = Counter()
    for t in terms:
        try:
            per_ns[go.get_namespace(t)] += 1
        except KeyError:
            per_ns['unknown'] += 1
    for ns, n in sorted(per_ns.items()):
        logging.info('  %s: %d terms', ns, n)

    if terms:
        kept_counts = [cnt[t] for t in terms]
        assert min(kept_counts) >= min_count, 'Found kept term below min_count!'
        logging.info('Kept term count stats in 90%% train: min=%d, median=%.1f, max=%d, rare(<100)=%d',
                     min(kept_counts), float(pd.Series(kept_counts).median()),
                     max(kept_counts), sum(1 for c in kept_counts if c < 100))

    pd.DataFrame({'terms': terms}).to_pickle(out_terms_file)
    logging.info('Saved %d terms to %s', len(terms), out_terms_file)


if __name__ == '__main__':
    main()
