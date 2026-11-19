#!/usr/bin/env python
"""Compute class-centric AUROC (overall, per sub-ontology, and rare <100 terms)
plus validation loss summaries across all trained DeepGOPlus models.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from utils import Ontology, FUNC_DICT, NAMESPACES


def main():
    go_rels = Ontology('data/go.obo', with_rels=True)
    terms = pd.read_pickle('data/terms.pkl')['terms'].values.flatten()
    t_idx = {str(t): i for i, t in enumerate(terms)}
    train_df = pd.read_pickle('data/train_data.pkl')
    tr_pos = np.zeros(len(terms), dtype=np.int32)
    for ann in train_df['prop_annotations'].values:
        for t in ann:
            j = t_idx.get(t)
            if j is not None:
                tr_pos[j] += 1

    ont_masks = {}
    for ont in ['mf', 'bp', 'cc']:
        gs = go_rels.get_namespace_terms(NAMESPACES[ont])
        gs.discard(FUNC_DICT[ont])
        ont_masks[ont] = np.array([str(t) in gs for t in terms], dtype=bool)

    models = [
        ('DeepGOPlus dense (orig)',   'data/predictions.pkl',                    'data/training.csv'),
        ('DeepGOPlus dense+prior',    'data/predictions_dense_prior.pkl',        'data/training_dense_prior.csv'),
        ('Random subspace (old)',     'data/predictions_random_norm_prior.pkl',  'data/training_random_norm_prior.csv'),
        ('Anc2vec subspace (old)',    'data/predictions_anc2vec_norm_prior.pkl', 'data/training_anc2vec_norm_prior.csv'),
        ('Text subspace (old)',       'data/predictions_text_norm_prior.pkl',    'data/training_text_norm_prior.csv'),
        ('Cooc subspace (old)',       'data/predictions_cooc_norm_prior.pkl',    'data/training_cooc_norm_prior.csv'),
        ('Random SemLap50 (fixed)',   'data/predictions_random_lap50_prior.pkl', 'data/training_random_lap50_prior.csv'),
        ('Anc2vec SemLap50 (fixed)',  'data/predictions_anc2vec_lap50_prior.pkl','data/training_anc2vec_lap50_prior.csv'),
        ('Text SemLap50 (fixed)',     'data/predictions_text_lap50_prior.pkl',   'data/training_text_lap50_prior.csv'),
        ('Cooc SemLap50 (fixed)',     'data/predictions_cooc_lap50_prior.pkl',   'data/training_cooc_lap50_prior.csv'),
    ]

    rows = []
    for name, pkl_path, csv_path in models:
        if not os.path.isfile(pkl_path):
            continue
        df = pd.read_pickle(pkl_path)
        Y = np.vstack(df['labels'].values)
        P = np.vstack(df['preds'].values)
        te_pos = Y.sum(axis=0)
        mask = (te_pos >= 5) & (te_pos <= len(Y) - 5)
        rare = mask & (tr_pos < 100)

        def mean_auc(m):
            cols = np.where(m)[0]
            aucs = np.empty(len(cols), dtype=np.float64)
            for ii, c in enumerate(cols):
                y = Y[:, c]
                n1 = te_pos[c]
                n0 = len(y) - n1
                r = rankdata(P[:, c])
                aucs[ii] = (r[y > 0.5].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            return float(np.mean(aucs)), len(cols)

        auc_all, n_all = mean_auc(mask)
        auc_mf, _ = mean_auc(mask & ont_masks['mf'])
        auc_bp, _ = mean_auc(mask & ont_masks['bp'])
        auc_cc, _ = mean_auc(mask & ont_masks['cc'])
        auc_rare, n_rare = mean_auc(rare)

        best_va = None
        if os.path.isfile(csv_path):
            hist = pd.read_csv(csv_path)
            if 'val_loss' in hist.columns:
                best_va = float(hist['val_loss'].min())

        rows.append({
            'Model': name,
            'Best_Val_Loss': round(best_va, 5) if best_va is not None else None,
            f'Class_AUC_All({n_all})': round(auc_all, 4),
            'Class_AUC_MF': round(auc_mf, 4),
            'Class_AUC_BP': round(auc_bp, 4),
            'Class_AUC_CC': round(auc_cc, 4),
            f'Rare_lt100_AUC({n_rare})': round(auc_rare, 4),
        })

    out_df = pd.DataFrame(rows)
    out_csv = 'results_cafa5/class_auc_comparison.csv'
    out_df.to_csv(out_csv, index=False)
    print(out_df.to_string(index=False))
    print(f'\nSaved {out_csv}')


if __name__ == '__main__':
    main()
