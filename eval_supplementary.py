#!/usr/bin/env python
"""Unified Reproducible Supplementary Evaluation & Bootstrap Significance Suite (HIGH-02 fix).

Generates and archives in `--out-dir` every supplementary benchmark table and statistical test:
  1. `protein_centric_full.csv`: Official CAFA5 IA-weighted `wFmax`/`wAUPR`, unweighted `Fmax`,
     90%-train `Smin`, anchored full-grid `AUPR`, and diagnostic `AUPR_unanchored_001` across
     CNN-only, DIAMOND-only, and Hybrid models (Tables 5.1, 5.2, 5.5, 5.6 & Appendix A).
  2. `frequency_bins_class_metrics.csv`: 90%-train frequency-bin breakdowns (`Rare [50,100)`,
     `Low [100,250)`, `Medium [250,1000)`, `Frequent >=1000`) for both unpropagated and
     True-Path-propagated Macro AUROC and Macro AUPR (Table 5.4).
  3. `paired_bootstrap_tests.csv` & `supplementary_summary.json`: Paired bootstrap significance
     tests (`B = 2,000` default) at BOTH protein-level and term-level with 95% CIs and two-sided
     bootstrap p-values.
"""
import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from eval_class_auc import (
    DEFAULT_MODELS,
    build_descendant_index_lists,
    propagate_prediction_matrix,
    per_term_auroc_and_aupr,
)
from evaluate_deepgoplus import (
    load_diamond_scores_strict,
    compute_blast_preds,
    blend_and_propagate_scores,
    evaluate_ontology_predictions,
)
from utils import Ontology, FUNC_DICT, NAMESPACES, load_ia_weights

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

FREQ_BINS = [
    ('Rare [50, 100)',      50,   100),
    ('Low [100, 250)',     100,   250),
    ('Medium [250, 1000)', 250,  1000),
    ('Frequent (>= 1000)', 1000, 10**9),
]


def parse_supp_models(specs):
    if not specs:
        out = []
        for name, pkl_p, _ in DEFAULT_MODELS:
            tag = os.path.basename(pkl_p).replace('predictions_', '').replace('.pkl', '')
            alpha_p = f'metadata/alphas_validation_{tag}.json' if tag != 'predictions' else 'metadata/alphas_validation.json'
            out.append((name, pkl_p, alpha_p))
        return out
    out = []
    for item in specs:
        if '=' not in item:
            raise ValueError(f'Invalid --model {item!r}; expected Name=pred_pkl[:alpha_json]')
        name, rest = item.split('=', 1)
        if ':' in rest:
            pkl_p, alpha_p = rest.split(':', 1)
        else:
            pkl_p, alpha_p = rest, ''
        out.append((name.strip(), pkl_p.strip(), alpha_p.strip()))
    return out


def two_sided_bootstrap_pvalue(deltas):
    arr = np.asarray(deltas, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float('nan')
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def term_level_paired_bootstrap(vals_a, vals_b, n_boot=2000, seed=0):
    """Resample evaluated GO terms with replacement (B draws)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    m = len(a)
    if m == 0:
        return {'obs_delta': None, 'ci95_low': None, 'ci95_high': None, 'p_value': None}
    obs = float(np.mean(a - b))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, m, size=(n_boot, m))
    diff = a - b
    boot_deltas = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        'obs_delta': round(obs, 6),
        'ci95_low': round(float(lo), 6),
        'ci95_high': round(float(hi), 6),
        'p_value': round(two_sided_bootstrap_pvalue(boot_deltas), 5),
    }


def protein_level_paired_bootstrap_auroc(Y, P_a, P_b, cols, n_boot=2000, seed=0):
    """Resample test proteins with replacement and recompute paired Macro/Rare AUROC delta."""
    if len(cols) == 0:
        return {'obs_delta': None, 'ci95_low': None, 'ci95_high': None, 'p_value': None}
    Y_sub = Y[:, cols]
    Pa_sub = P_a[:, cols]
    Pb_sub = P_b[:, cols]
    n_prot = len(Y_sub)

    def macro_auc_on_sample(idx):
        Ys = Y_sub[idx]
        n1 = Ys.sum(axis=0).astype(np.float64)
        valid = (n1 >= 1.0) & (n1 <= len(idx) - 1.0)
        if not np.any(valid):
            return float('nan')
        vc = np.where(valid)[0]
        da = np.empty(len(vc), dtype=np.float64)
        db = np.empty(len(vc), dtype=np.float64)
        for k_i, c in enumerate(vc):
            yk = Ys[:, c] > 0.5
            pos = n1[c]
            neg = float(len(idx)) - pos
            ra = rankdata(Pa_sub[idx, c])
            rb = rankdata(Pb_sub[idx, c])
            da[k_i] = (ra[yk].sum() - pos * (pos + 1.0) / 2.0) / (pos * neg)
            db[k_i] = (rb[yk].sum() - pos * (pos + 1.0) / 2.0) / (pos * neg)
        return float(np.mean(da - db))

    obs = macro_auc_on_sample(np.arange(n_prot))
    rng = np.random.RandomState(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        sample_idx = rng.randint(0, n_prot, size=n_prot)
        boot_deltas[b_i] = macro_auc_on_sample(sample_idx)
    finite = boot_deltas[np.isfinite(boot_deltas)]
    if len(finite) == 0:
        return {'obs_delta': round(obs, 6), 'ci95_low': None, 'ci95_high': None, 'p_value': None}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {
        'obs_delta': round(obs, 6),
        'ci95_low': round(float(lo), 6),
        'ci95_high': round(float(hi), 6),
        'p_value': round(two_sided_bootstrap_pvalue(finite), 5),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--go-file', default='data/go.obo')
    ap.add_argument('--ia-file', default='data/cafa5_eval/IA_t0.tsv')
    ap.add_argument('--terms-file', default='data/terms.pkl')
    ap.add_argument('--train-data-file', default='data/train_part.pkl',
                    help='Strictly 90% training split DataFrame')
    ap.add_argument('--test-diamond-file', default='data/test_diamond.res',
                    help='DIAMOND alignments searched strictly against data/train_part.dmnd')
    ap.add_argument('--model', action='append', default=[],
                    help='Repeatable Name=pred_pkl[:alpha_json]')
    ap.add_argument('--pair', action='append', default=[],
                    help='Repeatable ModelA:ModelB pair for paired bootstrap tests')
    ap.add_argument('--n-boot', type=int, default=2000,
                    help='Number of paired bootstrap resamples (default: 2000)')
    ap.add_argument('--min-test-pos', type=int, default=5)
    ap.add_argument('--rare-threshold', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', default='results_cafa5/supplementary')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    go_rels = Ontology(args.go_file, with_rels=True, include_regulates=False)
    ia_dict = load_ia_weights(args.ia_file, go=go_rels) if (args.ia_file and os.path.isfile(args.ia_file)) else None
    terms = [str(t) for t in pd.read_pickle(args.terms_file)['terms'].values.flatten()]
    t_idx = {t: i for i, t in enumerate(terms)}

    train_df = pd.read_pickle(args.train_data_file)
    go_rels.calculate_ic([set(x) for x in train_df['prop_annotations'].values])

    tr_pos = np.zeros(len(terms), dtype=np.int32)
    for ann in train_df['prop_annotations'].values:
        for t in set(ann):
            j = t_idx.get(t)
            if j is not None:
                tr_pos[j] += 1

    ont_masks = {}
    for ont in ['mf', 'bp', 'cc']:
        gs = go_rels.get_namespace_terms(NAMESPACES[ont])
        gs.discard(FUNC_DICT[ont])
        ont_masks[ont] = np.array([t in gs for t in terms], dtype=bool)
    non_root_mask = ont_masks['mf'] | ont_masks['bp'] | ont_masks['cc']
    desc_cols = build_descendant_index_lists(terms, go_rels)

    model_specs = [(n, p, a) for (n, p, a) in parse_supp_models(args.model) if os.path.isfile(p)]
    if not model_specs:
        raise SystemExit('No valid prediction files found for supplementary evaluation.')

    first_df = pd.read_pickle(model_specs[0][1])
    diamond_scores = load_diamond_scores_strict(
        args.test_diamond_file,
        set(train_df['proteins'].values),
        query_ids=set(first_df['proteins'].values),
    )
    blast_preds = compute_blast_preds(first_df, train_df, diamond_scores)

    prot_rows = []
    # DIAMOND-Only baseline
    if diamond_scores:
        for ont in ['mf', 'bp', 'cc']:
            prop_preds, go_set = blend_and_propagate_scores(first_df, blast_preds, terms, go_rels, ont, 1.0)
            labels = [set(x) & go_set for x in first_df['prop_annotations'].values]
            res = evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_preds)
            prot_rows.append({
                'Model': 'DIAMOND-Only', 'Stage': 'DIAMOND', 'Ontology': ont.upper(), 'Alpha': 1.0,
                'wFmax': round(res['wFmax'], 4), 'Fmax': round(res['Fmax'], 4),
                'Smin': round(res['Smin'], 3), 'AUPR': round(res['AUPR'], 4),
                'wAUPR': round(res['wAUPR'], 4), 'AUPR_unanchored_001': round(res['AUPR_unanchored_001'], 4),
            })

    freq_rows = []
    cached_for_boot = {}
    Y_ref = None

    for name, pkl_path, alpha_path in model_specs:
        df = pd.read_pickle(pkl_path)
        Y = np.vstack(df['labels'].values).astype(np.int32)
        P_raw = np.vstack(df['preds'].values).astype(np.float32)
        P_prop = propagate_prediction_matrix(P_raw, desc_cols)
        if Y_ref is None:
            Y_ref = Y

        # 1. Protein-centric CNN-only & Hybrid
        alphas = None
        if alpha_path and os.path.isfile(alpha_path):
            alphas = json.load(open(alpha_path, 'r'))['alphas']
        for ont in ['mf', 'bp', 'cc']:
            prop_cnn, go_set = blend_and_propagate_scores(df, blast_preds, terms, go_rels, ont, 0.0)
            labels = [set(x) & go_set for x in df['prop_annotations'].values]
            res_cnn = evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_cnn)
            prot_rows.append({
                'Model': name, 'Stage': 'CNN-Only', 'Ontology': ont.upper(), 'Alpha': 0.0,
                'wFmax': round(res_cnn['wFmax'], 4), 'Fmax': round(res_cnn['Fmax'], 4),
                'Smin': round(res_cnn['Smin'], 3), 'AUPR': round(res_cnn['AUPR'], 4),
                'wAUPR': round(res_cnn['wAUPR'], 4), 'AUPR_unanchored_001': round(res_cnn['AUPR_unanchored_001'], 4),
            })
            if alphas is not None and ont in alphas:
                a_val = float(alphas[ont])
                prop_hyb, _ = blend_and_propagate_scores(df, blast_preds, terms, go_rels, ont, a_val)
                res_hyb = evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_hyb)
                prot_rows.append({
                    'Model': name, 'Stage': 'Hybrid', 'Ontology': ont.upper(), 'Alpha': a_val,
                    'wFmax': round(res_hyb['wFmax'], 4), 'Fmax': round(res_hyb['Fmax'], 4),
                    'Smin': round(res_hyb['Smin'], 3), 'AUPR': round(res_hyb['AUPR'], 4),
                    'wAUPR': round(res_hyb['wAUPR'], 4), 'AUPR_unanchored_001': round(res_hyb['AUPR_unanchored_001'], 4),
                })

        # 2. Frequency-bin class-centric breakdown (90%-train counts strictly)
        te_pos = Y.sum(axis=0)
        k = args.min_test_pos
        eval_mask = non_root_mask & (te_pos >= k) & (te_pos <= len(Y) - k)

        for bin_label, lo, hi in [('All Evaluated', 0, 10**9)] + FREQ_BINS:
            b_cols = np.where(eval_mask & (tr_pos >= lo) & (tr_pos < hi))[0]
            if len(b_cols) == 0:
                continue
            raw_auc, raw_ap = per_term_auroc_and_aupr(Y, P_raw, b_cols)
            prp_auc, prp_ap = per_term_auroc_and_aupr(Y, P_prop, b_cols)
            freq_rows.append({
                'Model': name,
                'Frequency_Bin': bin_label,
                'N_Terms': int(len(b_cols)),
                'Macro_AUROC': round(float(np.mean(raw_auc)), 4),
                'Macro_AUPR': round(float(np.mean(raw_ap)), 4),
                'Prop_Macro_AUROC': round(float(np.mean(prp_auc)), 4),
                'Prop_Macro_AUPR': round(float(np.mean(prp_ap)), 4),
            })

        cols_all = np.where(eval_mask)[0]
        cols_rare = np.where(eval_mask & (tr_pos < args.rare_threshold))[0]
        auc_all_vec, ap_all_vec = per_term_auroc_and_aupr(Y, P_raw, cols_all)
        auc_rare_vec, ap_rare_vec = per_term_auroc_and_aupr(Y, P_raw, cols_rare)
        cached_for_boot[name] = {
            'P_raw': P_raw,
            'cols_all': cols_all,
            'cols_rare': cols_rare,
            'auc_all_vec': auc_all_vec,
            'ap_all_vec': ap_all_vec,
            'auc_rare_vec': auc_rare_vec,
            'ap_rare_vec': ap_rare_vec,
        }

    # 3. Paired bootstrap significance testing (protein-level & term-level)
    pairs = []
    if args.pair:
        for pr in args.pair:
            a_name, b_name = pr.split(':', 1)
            if a_name in cached_for_boot and b_name in cached_for_boot:
                pairs.append((a_name, b_name))
    else:
        names = list(cached_for_boot.keys())
        ref = 'Dense+Prior' if 'Dense+Prior' in cached_for_boot else names[0]
        for nm in names:
            if nm != ref:
                pairs.append((nm, ref))

    boot_rows = []
    for name_a, name_b in pairs:
        ca, cb = cached_for_boot[name_a], cached_for_boot[name_b]
        cols_all = ca['cols_all']
        cols_rare = ca['cols_rare']

        t_all = term_level_paired_bootstrap(ca['auc_all_vec'], cb['auc_all_vec'], args.n_boot, args.seed)
        t_rare = term_level_paired_bootstrap(ca['auc_rare_vec'], cb['auc_rare_vec'], args.n_boot, args.seed)
        t_ap_rare = term_level_paired_bootstrap(ca['ap_rare_vec'], cb['ap_rare_vec'], args.n_boot, args.seed)
        p_all = protein_level_paired_bootstrap_auroc(Y_ref, ca['P_raw'], cb['P_raw'], cols_all, args.n_boot, args.seed)
        p_rare = protein_level_paired_bootstrap_auroc(Y_ref, ca['P_raw'], cb['P_raw'], cols_rare, args.n_boot, args.seed)

        for metric_name, level, res_d in [
            ('Macro_AUROC_All', 'term_bootstrap', t_all),
            ('Macro_AUROC_All', 'protein_bootstrap', p_all),
            (f'Rare_lt{args.rare_threshold}_AUROC', 'term_bootstrap', t_rare),
            (f'Rare_lt{args.rare_threshold}_AUROC', 'protein_bootstrap', p_rare),
            (f'Rare_lt{args.rare_threshold}_AUPR', 'term_bootstrap', t_ap_rare),
        ]:
            row = {'Model_A': name_a, 'Model_B': name_b, 'Metric': metric_name,
                   'Bootstrap_Level': level, 'N_Boot': args.n_boot}
            row.update(res_d)
            boot_rows.append(row)

    prot_csv = os.path.join(args.out_dir, 'protein_centric_full.csv')
    freq_csv = os.path.join(args.out_dir, 'frequency_bins_class_metrics.csv')
    boot_csv = os.path.join(args.out_dir, 'paired_bootstrap_tests.csv')
    sum_json = os.path.join(args.out_dir, 'supplementary_summary.json')

    pd.DataFrame(prot_rows).to_csv(prot_csv, index=False)
    pd.DataFrame(freq_rows).to_csv(freq_csv, index=False)
    pd.DataFrame(boot_rows).to_csv(boot_csv, index=False)
    with open(sum_json, 'w', encoding='utf-8') as fp:
        json.dump({
            'n_boot': args.n_boot,
            'seed': args.seed,
            'train_reference': args.train_data_file,
            'diamond_reference': args.test_diamond_file,
            'protein_centric_rows': len(prot_rows),
            'frequency_bin_rows': len(freq_rows),
            'bootstrap_rows': len(boot_rows),
        }, fp, indent=2)
    logging.info('Saved supplementary suite outputs to %s', args.out_dir)


if __name__ == '__main__':
    main()
