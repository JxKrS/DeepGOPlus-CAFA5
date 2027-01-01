#!/usr/bin/env python
"""Root-Excluded & True-Path Class-Centric AUROC + AUPR Evaluation (MED-03, MED-04, LOW-02 fix).

Clean-room guarantees:
  * Excludes ALL 3 GO subontology root terms (`GO:0003674`, `GO:0008150`, `GO:0005575`) from
    `Class_AUC_All` so `n_all == n_mf + n_bp + n_cc` (exact union `MF + BP + CC`).
  * Computes `Rare < 100` (`n_i < 100`) strictly from 90%-train `data/train_part.pkl`.
  * Reports BOTH unpropagated (`P_raw`) and True-Path-propagated (`P_prop`, max score over
    strict 2-relation descendants in `terms.pkl`) Macro/Rare AUROC and Macro/Rare AUPR.
  * Fully CLI-parameterized (`--out-csv`, `--train-data-file`, `--model`, etc.) with zero
    hardcoded repository write paths.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from utils import Ontology, FUNC_DICT, NAMESPACES

DEFAULT_MODELS = [
    ('Dense (Baseline)',          'data/predictions_dense.pkl',                        'data/training_dense.csv'),
    ('Dense (Legacy Filename)',   'data/predictions.pkl',                              'data/training.csv'),
    ('Dense+Prior',               'data/predictions_dense_prior.pkl',                  'data/training_dense_prior.csv'),
    ('Random Subspace',           'data/predictions_random_norm_prior.pkl',            'data/training_random_norm_prior.csv'),
    ('Anc2Vec Subspace',          'data/predictions_anc2vec_norm_prior.pkl',           'data/training_anc2vec_norm_prior.csv'),
    ('Text Subspace',             'data/predictions_text_norm_prior.pkl',              'data/training_text_norm_prior.csv'),
    ('Cooc Subspace',             'data/predictions_cooc_norm_prior.pkl',              'data/training_cooc_norm_prior.csv'),
    ('Random SemLap50',           'data/predictions_random_lap50_prior.pkl',           'data/training_random_lap50_prior.csv'),
    ('Anc2Vec SemLap50',          'data/predictions_anc2vec_lap50_prior.pkl',          'data/training_anc2vec_lap50_prior.csv'),
    ('Text SemLap50',             'data/predictions_text_lap50_prior.pkl',             'data/training_text_lap50_prior.csv'),
    ('Cooc SemLap50',             'data/predictions_cooc_lap50_prior.pkl',             'data/training_cooc_lap50_prior.csv'),
    ('Shuffled Anc2Vec SemLap50', 'data/predictions_anc2vec_shuffled_lap50_prior.pkl', 'data/training_anc2vec_shuffled_lap50_prior.csv'),
]


def build_descendant_index_lists(terms, go_rels):
    """For each column u in `terms`, list all columns v in `terms` such that u in Anc(v)."""
    t_idx = {str(t): i for i, t in enumerate(terms)}
    desc_cols = [[i] for i in range(len(terms))]
    for v_col, t in enumerate(terms):
        for anc in go_rels.get_anchestors(str(t)):
            u_col = t_idx.get(anc)
            if u_col is not None and u_col != v_col:
                desc_cols[u_col].append(v_col)
    return [np.array(sorted(set(lst)), dtype=np.int32) for lst in desc_cols]


def propagate_prediction_matrix(P, desc_cols):
    """Enforce True-Path consistency: P_prop[:, u] = max_{v in Desc(u)} P[:, v]."""
    P_prop = np.empty_like(P, dtype=np.float32)
    for u, cols in enumerate(desc_cols):
        if len(cols) == 1:
            P_prop[:, u] = P[:, cols[0]]
        else:
            P_prop[:, u] = np.max(P[:, cols], axis=1)
    return P_prop


def per_term_auroc_and_aupr(Y, P, col_indices):
    """Return arrays (aurocs, auprs) across `col_indices`."""
    n_samples = float(len(Y))
    aurocs = np.empty(len(col_indices), dtype=np.float64)
    auprs = np.empty(len(col_indices), dtype=np.float64)
    for ii, c in enumerate(col_indices):
        y = Y[:, c]
        s = P[:, c]
        n1 = float(y.sum())
        n0 = n_samples - n1
        r = rankdata(s)
        aurocs[ii] = (r[y > 0.5].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)
        auprs[ii] = float(average_precision_score(y, s))
    return aurocs, auprs


def parse_model_specs(specs):
    if not specs:
        return DEFAULT_MODELS
    parsed = []
    for item in specs:
        if '=' not in item:
            raise ValueError(f'Invalid --model spec {item!r}; expected Name=pred_pkl[:train_csv]')
        name, rest = item.split('=', 1)
        if ':' in rest:
            pkl_p, csv_p = rest.split(':', 1)
        else:
            pkl_p, csv_p = rest, ''
        parsed.append((name.strip(), pkl_p.strip(), csv_p.strip()))
    return parsed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--go-file', default='data/go.obo')
    ap.add_argument('--terms-file', default='data/terms.pkl')
    ap.add_argument('--train-data-file', default='data/train_part.pkl',
                    help='Strictly 90% training split DataFrame (MED-03 fix)')
    ap.add_argument('--out-csv', default='results_cafa5/class_auc_comparison.csv')
    ap.add_argument('--min-test-pos', type=int, default=5,
                    help='Minimum positives and negatives in test set to score a class (default: 5)')
    ap.add_argument('--rare-threshold', type=int, default=100,
                    help='90%-train positive count threshold defining Rare terms (default: <100)')
    ap.add_argument('--model', action='append', default=[],
                    help='Repeatable Name=pred_pkl[:train_csv] overriding default model list')
    args = ap.parse_args()

    go_rels = Ontology(args.go_file, with_rels=True, include_regulates=False)
    terms = [str(t) for t in pd.read_pickle(args.terms_file)['terms'].values.flatten()]
    t_idx = {t: i for i, t in enumerate(terms)}
    train_df = pd.read_pickle(args.train_data_file)

    tr_pos = np.zeros(len(terms), dtype=np.int32)
    for ann in train_df['prop_annotations'].values:
        for t in set(ann):
            j = t_idx.get(t)
            if j is not None:
                tr_pos[j] += 1

    ont_masks = {}
    for ont in ['mf', 'bp', 'cc']:
        gs = go_rels.get_namespace_terms(NAMESPACES[ont])
        gs.discard(FUNC_DICT[ont])  # Exclude subontology root
        ont_masks[ont] = np.array([t in gs for t in terms], dtype=bool)

    # MED-04 fix: root terms excluded from overall mask so All == exact union MF + BP + CC
    non_root_mask = ont_masks['mf'] | ont_masks['bp'] | ont_masks['cc']
    root_ids = set(FUNC_DICT.values())
    assert not any(terms[i] in root_ids for i in np.where(non_root_mask)[0]), 'Root leaked into mask!'

    desc_cols = build_descendant_index_lists(terms, go_rels)
    models = parse_model_specs(args.model)

    rows = []
    n_all_ref, n_rare_ref = None, None
    for name, pkl_path, csv_path in models:
        if not os.path.isfile(pkl_path):
            continue
        df = pd.read_pickle(pkl_path)
        Y = np.vstack(df['labels'].values).astype(np.int32)
        P_raw = np.vstack(df['preds'].values).astype(np.float32)
        P_prop = propagate_prediction_matrix(P_raw, desc_cols)

        te_pos = Y.sum(axis=0)
        k = args.min_test_pos
        mask = non_root_mask & (te_pos >= k) & (te_pos <= len(Y) - k)
        rare = mask & (tr_pos < args.rare_threshold)

        cols_all = np.where(mask)[0]
        cols_mf = np.where(mask & ont_masks['mf'])[0]
        cols_bp = np.where(mask & ont_masks['bp'])[0]
        cols_cc = np.where(mask & ont_masks['cc'])[0]
        cols_rare = np.where(rare)[0]
        assert len(cols_all) == len(cols_mf) + len(cols_bp) + len(cols_cc), 'Union mismatch!'

        n_all_ref = len(cols_all)
        n_rare_ref = len(cols_rare)

        def mean_pair(P_mat, cols):
            if len(cols) == 0:
                return float('nan'), float('nan')
            aucs, aps = per_term_auroc_and_aupr(Y, P_mat, cols)
            return float(np.mean(aucs)), float(np.mean(aps))

        auc_all, ap_all = mean_pair(P_raw, cols_all)
        auc_mf, _ = mean_pair(P_raw, cols_mf)
        auc_bp, _ = mean_pair(P_raw, cols_bp)
        auc_cc, _ = mean_pair(P_raw, cols_cc)
        auc_rare, ap_rare = mean_pair(P_raw, cols_rare)

        p_auc_all, p_ap_all = mean_pair(P_prop, cols_all)
        p_auc_mf, _ = mean_pair(P_prop, cols_mf)
        p_auc_bp, _ = mean_pair(P_prop, cols_bp)
        p_auc_cc, _ = mean_pair(P_prop, cols_cc)
        p_auc_rare, p_ap_rare = mean_pair(P_prop, cols_rare)

        best_va = None
        if csv_path and os.path.isfile(csv_path):
            hist = pd.read_csv(csv_path)
            if 'val_loss' in hist.columns:
                best_va = float(hist['val_loss'].min())

        rows.append({
            'Model': name,
            'Best_Val_Loss': round(best_va, 5) if best_va is not None else None,
            f'Class_AUC_All({n_all_ref})': round(auc_all, 4) if not np.isnan(auc_all) else None,
            'Class_AUC_MF': round(auc_mf, 4) if not np.isnan(auc_mf) else None,
            'Class_AUC_BP': round(auc_bp, 4) if not np.isnan(auc_bp) else None,
            'Class_AUC_CC': round(auc_cc, 4) if not np.isnan(auc_cc) else None,
            f'Rare_lt{args.rare_threshold}_AUC({n_rare_ref})': round(auc_rare, 4) if not np.isnan(auc_rare) else None,
            'Macro_AUPR_All': round(ap_all, 4) if not np.isnan(ap_all) else None,
            f'Rare_lt{args.rare_threshold}_AUPR': round(ap_rare, 4) if not np.isnan(ap_rare) else None,
            f'Prop_Class_AUC_All({n_all_ref})': round(p_auc_all, 4) if not np.isnan(p_auc_all) else None,
            'Prop_Class_AUC_MF': round(p_auc_mf, 4) if not np.isnan(p_auc_mf) else None,
            'Prop_Class_AUC_BP': round(p_auc_bp, 4) if not np.isnan(p_auc_bp) else None,
            'Prop_Class_AUC_CC': round(p_auc_cc, 4) if not np.isnan(p_auc_cc) else None,
            f'Prop_Rare_lt{args.rare_threshold}_AUC({n_rare_ref})': round(p_auc_rare, 4) if not np.isnan(p_auc_rare) else None,
            'Prop_Macro_AUPR_All': round(p_ap_all, 4) if not np.isnan(p_ap_all) else None,
            f'Prop_Rare_lt{args.rare_threshold}_AUPR': round(p_ap_rare, 4) if not np.isnan(p_ap_rare) else None,
        })

    if not rows:
        raise SystemExit('No prediction files found to evaluate.')

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(out_df.to_string(index=False))
    print(f'\nSaved {args.out_csv}')


if __name__ == '__main__':
    main()
