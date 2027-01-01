#!/usr/bin/env python
"""Tune DIAMOND + CNN hybrid blending weights alpha_o strictly on validation proteins (CRIT-02 fix).

Clean-room guarantees:
  * Searches strictly against 90%-train `data/train_part.pkl` + `data/valid_diamond.res`.
  * Enforces 0 self-hits and 0 non-train_part targets via `load_diamond_scores_strict()`.
  * Uses strict 2-relation GO closure (`is_a` + `part_of` ONLY) and 90%-train IC weights.
"""

import json
import logging
import os
import time

import click as ck
from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from evaluate_deepgoplus import (
    GRID_001_THRESHOLDS,
    load_diamond_scores_strict,
    compute_blast_preds,
    blend_and_propagate_scores,
    evaluate_ontology_predictions,
)
from utils import Ontology, load_ia_weights

logging.basicConfig(format='%(levelname)s:%(message)s', level=logging.INFO)


def eval_single_alpha(alpha, ont, valid_df, blast_preds, go_rels, ia_dict, terms):
    t0 = time.time()
    prop_preds, go_set = blend_and_propagate_scores(valid_df, blast_preds, terms, go_rels, ont, alpha)
    labels = [set(x) & go_set for x in valid_df['prop_annotations'].values]
    res = evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_preds, thresholds=GRID_001_THRESHOLDS)
    smin_scaled = res['Smin'] / (15.0 if ont == 'mf' else (40.0 if ont == 'bp' else 10.0))
    score = float(smin_scaled - res['Fmax'] - res['AUPR'])
    logging.info('DONE alpha=%.2f fmax=%.3f wfmax=%.3f smin_scaled=%.3f aupr=%.3f (%.1fs)',
                 alpha, res['Fmax'], res['wFmax'], smin_scaled, res['AUPR'], time.time() - t0)
    return alpha, score


@ck.command()
@ck.option('--go-file', '-gf', default='data/go.obo')
@ck.option('--ia-file', default='data/cafa5_eval/IA_t0.tsv')
@ck.option('--train-data-file', '-trdf', default='data/train_part.pkl',
           help='Strictly 90% training split DataFrame')
@ck.option('--test-data-file', '-tsdf', default='data/valid_predictions.pkl',
           help='Validation predictions DataFrame (NEVER test_data.pkl!)')
@ck.option('--terms-file', '-tf', default='data/terms.pkl')
@ck.option('--diamond-scores-file', '-dsf', default='data/valid_diamond.res',
           help='Validation DIAMOND output searched strictly against data/train_part.dmnd')
@ck.option('--ont', '-o', default='mf', type=ck.Choice(['mf', 'bp', 'cc']))
@ck.option('--metadata-file', '-mf', default='metadata/alphas_start.json')
@ck.option('--out-metadata-file', '-omf', default='metadata/alphas_validation.json')
@ck.option('--max-proteins', '-mp', default=2000, type=int,
           help='Tune on a deterministic validation subset (seed=0); 0 = all validation proteins')
@ck.option('--alpha-min', default=45, type=int)
@ck.option('--alpha-max', default=75, type=int)
@ck.option('--num-cores', default=2, type=int)
def main(go_file, ia_file, train_data_file, test_data_file, terms_file,
         diamond_scores_file, ont, metadata_file, out_metadata_file,
         max_proteins, alpha_min, alpha_max, num_cores):
    base_eval = os.path.basename(os.path.abspath(test_data_file)).lower()
    if base_eval == 'test_data.pkl' or base_eval.startswith('predictions'):
        logging.warning('Note: --test-data-file is %s; ensure this is a VALIDATION prediction file!',
                        test_data_file)

    go_rels = Ontology(go_file, with_rels=True, include_regulates=False)
    ia_dict = load_ia_weights(ia_file, go=go_rels) if (ia_file and os.path.isfile(ia_file)) else None
    terms = [str(t) for t in pd.read_pickle(terms_file)['terms'].values.flatten()]

    train_df = pd.read_pickle(train_data_file)
    valid_df = pd.read_pickle(test_data_file)
    if max_proteins and len(valid_df) > max_proteins:
        valid_df = valid_df.sample(n=max_proteins, random_state=0).reset_index(drop=True)
    logging.info('Validation proteins used for alpha_%s tuning: %d', ont, len(valid_df))

    go_rels.calculate_ic([set(x) for x in train_df['prop_annotations'].values])
    diamond_scores = load_diamond_scores_strict(
        diamond_scores_file,
        set(train_df['proteins'].values),
        query_ids=set(valid_df['proteins'].values),
    )
    blast_preds = compute_blast_preds(valid_df, train_df, diamond_scores)

    src = out_metadata_file if os.path.exists(out_metadata_file) else metadata_file
    if os.path.exists(src):
        with open(src, 'r') as f:
            alpha_data = json.load(f)
    else:
        alpha_data = {'alphas': {'mf': 0.5, 'bp': 0.5, 'cc': 0.5}}

    grid = [i / 100.0 for i in range(alpha_min, alpha_max)]
    results = Parallel(n_jobs=num_cores)(
        delayed(eval_single_alpha)(a, ont, valid_df, blast_preds, go_rels, ia_dict, terms)
        for a in grid
    )
    chosen_alpha = min(results, key=lambda x: x[1])[0]
    alpha_data['alphas'][ont] = chosen_alpha
    logging.info('CHOSEN alpha for %s: %.2f', ont, chosen_alpha)

    os.makedirs(os.path.dirname(os.path.abspath(out_metadata_file)), exist_ok=True)
    with open(out_metadata_file, 'w') as f:
        json.dump(alpha_data, f)


if __name__ == '__main__':
    main()
