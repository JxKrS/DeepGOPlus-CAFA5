#!/usr/bin/env python
"""Standardized CAFA5 + DeepGOPlus Protein-Centric Evaluation (CRIT-02, MED-01, MED-02, LOW-02 fix).

Computes for any CNN-only (alpha=0), DIAMOND-only (alpha=1), or Hybrid model:
  1. Official CAFA5 IA-weighted Fmax (`wFmax`) & IA-weighted anchored AUPR (`wAUPR`) using
     `data/cafa5_eval/IA_t0.tsv` aligned strictly by `GO:xxxxxxx` ID.
  2. Unweighted CAFA protein-centric `Fmax` (precision over proteins with >=1 prediction at t;
     recall over all evaluated proteins with >=1 ground-truth term in sub-ontology).
  3. `Smin` using IC weights computed strictly from 90%-train `data/train_part.pkl`.
  4. Properly anchored protein-centric `AUPR` (anchored at `(recall=0, precision=p_0)` across an
     extended sub-0.01 threshold sweep `1e-4..1.00`, eliminating t=0.01 truncation bias against
     prior-calibrated heads), plus diagnostic `AUPR_unanchored_001`.
  5. Strict 90%-train DIAMOND target integrity guard (`RuntimeError` if any alignment target is
     outside `train_part.pkl` or is a self-hit).
"""

import json
import logging
import math
import os

import click as ck
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, matthews_corrcoef

from utils import FUNC_DICT, Ontology, NAMESPACES, load_ia_weights

logging.basicConfig(format='%(levelname)s:%(message)s', level=logging.INFO)

SUB_001_THRESHOLDS = [1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7.5e-3]
GRID_001_THRESHOLDS = [t / 100.0 for t in range(1, 101)]
FULL_THRESHOLDS = SUB_001_THRESHOLDS + GRID_001_THRESHOLDS


def compute_roc(labels, preds):
    fpr, tpr, _ = roc_curve(labels.flatten(), preds.flatten())
    return auc(fpr, tpr)


def compute_mcc(labels, preds):
    return matthews_corrcoef(labels.flatten(), preds.flatten())


def compute_anchored_aupr(recalls, precisions):
    """Compute left-anchored protein-centric AUPR integrating from recall=0.0 to max_recall.

    Anchors `(recall=0.0, precision=p_0)` where `p_0` is the precision at the highest-threshold
    (lowest positive recall) operating point, preventing truncation of `[0, recall_min]`.
    """
    rec = np.asarray(recalls, dtype=np.float64)
    prec = np.asarray(precisions, dtype=np.float64)
    if len(rec) == 0:
        return 0.0
    order = np.argsort(rec, kind='mergesort')
    rec_s = rec[order]
    prec_s = prec[order]

    # Collapse duplicate recall values by taking max precision at identical recall
    uniq_r, uniq_p = [], []
    for r_val, p_val in zip(rec_s, prec_s):
        if uniq_r and abs(r_val - uniq_r[-1]) < 1e-12:
            if p_val > uniq_p[-1]:
                uniq_p[-1] = p_val
        else:
            uniq_r.append(float(r_val))
            uniq_p.append(float(p_val))

    if uniq_r[0] > 0.0:
        p0 = uniq_p[0]
        uniq_r = [0.0] + uniq_r
        uniq_p = [p0] + uniq_p
    elif len(uniq_r) > 1 and uniq_p[0] == 0.0:
        # Threshold t=1.0 often predicts 0 terms (recall=0, prec=0); anchor p0 to first non-empty prec
        pos_idx = next((k for k, r_v in enumerate(uniq_r) if r_v > 0.0), None)
        if pos_idx is not None:
            uniq_p[0] = uniq_p[pos_idx]

    _trapz = getattr(np, 'trapezoid', None) or np.trapz
    return float(_trapz(np.asarray(uniq_p), np.asarray(uniq_r)))


def compute_unanchored_aupr(recalls, precisions):
    rec = np.asarray(recalls, dtype=np.float64)
    prec = np.asarray(precisions, dtype=np.float64)
    if len(rec) == 0:
        return 0.0
    idx = np.argsort(rec)
    _trapz = getattr(np, 'trapezoid', None) or np.trapz
    return float(_trapz(prec[idx], rec[idx]))


def load_diamond_scores_strict(diamond_scores_file, valid_target_ids, query_ids=None):
    """Load DIAMOND bitscores and assert 100% of targets reside in 90% `train_part.pkl` (0 leaks)."""
    diamond_scores = {}
    if not diamond_scores_file or not os.path.isfile(diamond_scores_file):
        return diamond_scores
    leaked_targets = set()
    self_hits = 0
    with open(diamond_scores_file, 'r') as f:
        for line in f:
            it = line.strip().split()
            if len(it) < 3:
                continue
            qid, sid, score = it[0], it[1], float(it[2])
            if qid == sid:
                self_hits += 1
            if sid not in valid_target_ids:
                leaked_targets.add(sid)
            if qid not in diamond_scores:
                diamond_scores[qid] = {}
            diamond_scores[qid][sid] = score
    if self_hits > 0:
        raise RuntimeError(
            f'DIAMOND self-hit leak in {diamond_scores_file}: found {self_hits} qseqid == sseqid rows!'
        )
    if leaked_targets:
        sample = sorted(leaked_targets)[:5]
        raise RuntimeError(
            f'DIAMOND reference leak in {diamond_scores_file}: {len(leaked_targets)} target IDs '
            f'are outside 90% train_part.pkl (e.g. {sample})!'
        )
    if query_ids is not None:
        overlap_qt = set(query_ids) & valid_target_ids
        if overlap_qt:
            raise RuntimeError(f'Query/reference ID overlap ({len(overlap_qt)} proteins)!')
    return diamond_scores


def compute_blast_preds(eval_df, train_df, diamond_scores):
    """Transfer 90%-train GO annotations via normalized DIAMOND bitscores (BlastKNN)."""
    annotations = [set(x) for x in train_df['prop_annotations'].values]
    prot_index = {row.proteins: i for i, row in enumerate(train_df.itertuples())}

    blast_preds = []
    for row in eval_df.itertuples():
        annots = {}
        prot_id = row.proteins
        if prot_id in diamond_scores:
            sim_prots = diamond_scores[prot_id]
            allgos = set()
            total_score = 0.0
            for p_id, score in sim_prots.items():
                allgos |= annotations[prot_index[p_id]]
                total_score += score
            if total_score > 0.0:
                for go_id in sorted(allgos):
                    s = 0.0
                    for p_id, score in sim_prots.items():
                        if go_id in annotations[prot_index[p_id]]:
                            s += score
                    annots[go_id] = float(s / total_score)
        blast_preds.append(annots)
    return blast_preds


def blend_and_propagate_scores(eval_df, blast_preds, terms, go_rels, ont, alpha):
    """Blend DIAMOND and CNN scores for sub-ontology `ont` and enforce True-Path max-ancestor closure.

    Because `u in Anc(v)` with `score(v) >= tau` <=> `max_{v: u in Anc(v)} score(v) >= tau`,
    propagating scores once up `go_rels` produces the exact thresholded ancestor sets at every `tau`.
    """
    go_set = go_rels.get_namespace_terms(NAMESPACES[ont])
    go_set.discard(FUNC_DICT[ont])

    anc_cache = {}

    def get_ont_anc(go_id):
        res = anc_cache.get(go_id)
        if res is None:
            res = go_rels.get_anchestors(go_id) & go_set
            anc_cache[go_id] = res
        return res

    ont_ns = NAMESPACES[ont]
    ont_term_indices = [
        (j, str(t)) for j, t in enumerate(terms)
        if go_rels.has_term(str(t)) and go_rels.get_namespace(str(t)) == ont_ns
    ]

    prop_preds = []
    a = float(alpha)
    one_minus_a = 1.0 - a
    for i, row in enumerate(eval_df.itertuples()):
        raw = {}
        if a > 0.0:
            for go_id, b_score in blast_preds[i].items():
                if go_rels.has_term(go_id) and go_rels.get_namespace(go_id) == ont_ns:
                    raw[go_id] = a * float(b_score)
        if one_minus_a > 0.0 and hasattr(row, 'preds') and row.preds is not None:
            p_arr = row.preds
            for j, go_id in ont_term_indices:
                c_score = one_minus_a * float(p_arr[j])
                if c_score > 0.0:
                    raw[go_id] = raw.get(go_id, 0.0) + c_score

        prop = {}
        for go_id, sc in raw.items():
            if sc <= 0.0:
                continue
            for anc_id in get_ont_anc(go_id):
                prev = prop.get(anc_id, 0.0)
                if sc > prev:
                    prop[anc_id] = sc
        prop_preds.append(prop)
    return prop_preds, go_set


def evaluate_annotations(go, real_annots, pred_annots):
    """Unweighted CAFA protein-centric Fscore, Precision, Recall, and IC-weighted Smin."""
    total = 0
    p = 0.0
    r = 0.0
    p_total = 0
    ru = 0.0
    mi = 0.0
    fps = []
    fns = []
    for i in range(len(real_annots)):
        if len(real_annots[i]) == 0:
            continue
        tp = set(real_annots[i]).intersection(set(pred_annots[i]))
        fp = pred_annots[i] - tp
        fn = real_annots[i] - tp
        for go_id in fp:
            mi += go.get_ic(go_id)
        for go_id in fn:
            ru += go.get_ic(go_id)
        fps.append(fp)
        fns.append(fn)
        tpn = len(tp)
        fpn = len(fp)
        fnn = len(fn)
        total += 1
        recall = tpn / (1.0 * (tpn + fnn))
        r += recall
        if len(pred_annots[i]) > 0:
            p_total += 1
            precision = tpn / (1.0 * (tpn + fpn))
            p += precision
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, fps, fns
    ru /= total
    mi /= total
    r /= total
    if p_total > 0:
        p /= p_total
    f = 0.0
    if p + r > 0:
        f = 2 * p * r / (p + r)
    s = math.sqrt(ru * ru + mi * mi)
    return f, p, r, s, ru, mi, fps, fns


def evaluate_weighted_annotations(ia_dict, real_annots, pred_annots):
    """Official CAFA5 Information-Accretion-weighted Fscore, Precision, and Recall."""
    w_total = 0
    wp_sum = 0.0
    wr_sum = 0.0
    wp_total = 0
    for i in range(len(real_annots)):
        t_set = real_annots[i]
        if not t_set:
            continue
        t_ia = sum(ia_dict.get(g, 0.0) for g in t_set)
        if t_ia <= 0.0:
            continue
        w_total += 1
        p_set = pred_annots[i]
        tp_ia = sum(ia_dict.get(g, 0.0) for g in (t_set & p_set))
        wr_sum += tp_ia / t_ia
        p_ia = sum(ia_dict.get(g, 0.0) for g in p_set)
        if p_ia > 0.0:
            wp_total += 1
            wp_sum += tp_ia / p_ia
    if w_total == 0:
        return 0.0, 0.0, 0.0
    wr = wr_sum / float(w_total)
    wp = (wp_sum / float(wp_total)) if wp_total > 0 else 0.0
    wf = (2.0 * wp * wr / (wp + wr)) if (wp + wr) > 0.0 else 0.0
    return wf, wp, wr


def evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_preds, thresholds=None):
    """Run full threshold sweep returning unweighted, IA-weighted, Smin, and anchored AUPR metrics."""
    if thresholds is None:
        thresholds = FULL_THRESHOLDS

    fmax, tmax = 0.0, 0.0
    fmax_001 = 0.0
    wfmax, wtmax = 0.0, 0.0
    smin = 1e9
    precisions, recalls = [], []
    w_precisions, w_recalls = [], []
    prec_001, rec_001 = [], []

    for tau in thresholds:
        preds = [
            {go_id for go_id, sc in p_dict.items() if sc >= tau}
            for p_dict in prop_preds
        ]
        fscore, prec, rec, s, _, _, _, _ = evaluate_annotations(go_rels, labels, preds)
        precisions.append(prec)
        recalls.append(rec)
        if fscore > fmax:
            fmax = fscore
            tmax = tau
        if s < smin:
            smin = s
        if tau >= 0.01 - 1e-9:
            prec_001.append(prec)
            rec_001.append(rec)
            if fscore > fmax_001:
                fmax_001 = fscore

        if ia_dict is not None:
            wf, wp, wr = evaluate_weighted_annotations(ia_dict, labels, preds)
            w_precisions.append(wp)
            w_recalls.append(wr)
            if wf > wfmax:
                wfmax = wf
                wtmax = tau

    if smin >= 1e8:
        smin = 0.0
    aupr_anchored = compute_anchored_aupr(recalls, precisions)
    aupr_unanchored_001 = compute_unanchored_aupr(rec_001, prec_001)
    waupr_anchored = compute_anchored_aupr(w_recalls, w_precisions) if ia_dict is not None else 0.0

    return {
        'Fmax': float(fmax),
        'threshold': float(tmax),
        'Fmax_grid001': float(fmax_001),
        'wFmax': float(wfmax),
        'wFmax_threshold': float(wtmax),
        'Smin': float(smin),
        'AUPR': float(aupr_anchored),
        'wAUPR': float(waupr_anchored),
        'AUPR_unanchored_001': float(aupr_unanchored_001),
        'precisions': np.asarray(precisions, dtype=np.float64),
        'recalls': np.asarray(recalls, dtype=np.float64),
        'w_precisions': np.asarray(w_precisions, dtype=np.float64),
        'w_recalls': np.asarray(w_recalls, dtype=np.float64),
        'thresholds': np.asarray(thresholds, dtype=np.float64),
    }


@ck.command()
@ck.option('--go-file', '-gf', default='data/go.obo', help='Gene Ontology OBO file')
@ck.option('--ia-file', default='data/cafa5_eval/IA_t0.tsv',
           help='Official CAFA5 Information Accretion TSV')
@ck.option('--train-data-file', '-trdf', default='data/train_part.pkl',
           help='Strictly 90% training split DataFrame (never 100% train+val pool)')
@ck.option('--test-data-file', '-tsdf', default='data/predictions.pkl',
           help='Evaluated predictions DataFrame')
@ck.option('--terms-file', '-tf', default='data/terms.pkl',
           help='Target GO vocabulary file')
@ck.option('--diamond-scores-file', '-dsf', default='data/test_diamond.res',
           help='DIAMOND alignment results searched strictly against data/train_part.dmnd')
@ck.option('--ont', '-o', default='mf', type=ck.Choice(['mf', 'bp', 'cc']),
           help='GO subontology (mf, bp, cc)')
@ck.option('--alpha', '-a', default=None, type=float,
           help='Optional explicit blend alpha in [0, 1] overriding --metadata-file')
@ck.option('--metadata-file', '-mf', default='metadata/alphas_cnn_only.json',
           help='JSON with blend alphas (`alphas.<ont>`)')
@ck.option('--out-dir', default='results',
           help='Output directory for PR curves and optional summaries (LOW-02 fix)')
@ck.option('--out-txt', default=None, help='Optional output text summary path')
@ck.option('--out-json', default=None, help='Optional output JSON metrics path')
@ck.option('--out-csv', default=None, help='Optional output single-row CSV path')
@ck.option('--no-plots', is_flag=True, default=False, help='Skip writing PDF/PKL PR curve files')
def main(go_file, ia_file, train_data_file, test_data_file, terms_file,
         diamond_scores_file, ont, alpha, metadata_file, out_dir, out_txt,
         out_json, out_csv, no_plots):
    if alpha is None:
        with open(metadata_file, 'r') as f:
            alpha = float(json.load(f)['alphas'][ont])
    else:
        alpha = float(alpha if alpha <= 1.0 else alpha / 100.0)

    go_rels = Ontology(go_file, with_rels=True, include_regulates=False)
    ia_dict = None
    missing_ia_count = 0
    if ia_file and os.path.isfile(ia_file):
        ia_dict = load_ia_weights(ia_file, go=go_rels)

    terms = [str(t) for t in pd.read_pickle(terms_file)['terms'].values.flatten()]
    train_df = pd.read_pickle(train_data_file)
    test_df = pd.read_pickle(test_data_file)

    # IC weights computed strictly from 90% train_part.pkl
    train_annots = [set(x) for x in train_df['prop_annotations'].values]
    go_rels.calculate_ic(train_annots)

    valid_target_ids = set(train_df['proteins'].values)
    diamond_scores = {}
    if alpha > 0.0:
        diamond_scores = load_diamond_scores_strict(
            diamond_scores_file, valid_target_ids, query_ids=set(test_df['proteins'].values)
        )
    blast_preds = compute_blast_preds(test_df, train_df, diamond_scores) if alpha > 0.0 else [{} for _ in range(len(test_df))]

    prop_preds, go_set = blend_and_propagate_scores(test_df, blast_preds, terms, go_rels, ont, alpha)
    if ia_dict is not None:
        missing_ia_count = sum(1 for g in go_set if g not in ia_dict)
        logging.info('CAFA5 IA weights loaded (%d total; %d missing in %s sub-ontology)',
                     len(ia_dict), missing_ia_count, ont)

    labels = [set(x) & go_set for x in test_df['prop_annotations'].values]
    res = evaluate_ontology_predictions(go_rels, ia_dict, labels, prop_preds)

    lines = [
        f'Length of test set: {len(test_df)}',
        f'alpha ({ont}) = {alpha:.2f}',
        f'missing_ia_terms: {missing_ia_count}',
        f"threshold: {res['threshold']:.4f}",
        f"Smin: {res['Smin']:.3f}",
        f"Fmax: {res['Fmax']:.3f}",
        f"wFmax: {res['wFmax']:.3f}",
        f"wFmax_threshold: {res['wFmax_threshold']:.4f}",
        f"AUPR: {res['AUPR']:.3f}",
        f"wAUPR: {res['wAUPR']:.3f}",
        f"AUPR_unanchored_001: {res['AUPR_unanchored_001']:.3f}",
    ]
    summary_text = '\n'.join(lines) + '\n'
    print(summary_text, end='')

    if out_txt:
        os.makedirs(os.path.dirname(os.path.abspath(out_txt)), exist_ok=True)
        with open(out_txt, 'w', encoding='utf-8') as fp:
            fp.write(summary_text)

    scalar_payload = {
        'ont': ont,
        'alpha': alpha,
        'n_test_proteins': len(test_df),
        'n_train_ref_proteins': len(train_df),
        'missing_ia_terms': missing_ia_count,
        'Fmax': res['Fmax'],
        'threshold': res['threshold'],
        'Fmax_grid001': res['Fmax_grid001'],
        'wFmax': res['wFmax'],
        'wFmax_threshold': res['wFmax_threshold'],
        'Smin': res['Smin'],
        'AUPR': res['AUPR'],
        'wAUPR': res['wAUPR'],
        'AUPR_unanchored_001': res['AUPR_unanchored_001'],
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as fp:
            json.dump(scalar_payload, fp, indent=2)
    if out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        pd.DataFrame([scalar_payload]).to_csv(out_csv, index=False)

    if not no_plots and out_dir:
        os.makedirs(out_dir, exist_ok=True)
        recalls = res['recalls']
        precisions = res['precisions']
        order = np.argsort(recalls)
        plt.figure()
        plt.plot(recalls[order], precisions[order], color='darkorange',
                 lw=2, label=f"Anchored AUPR (area = {res['AUPR']:0.3f})")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve ({ont.upper()}, alpha={alpha:0.2f})')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(out_dir, f'aupr_{ont}_{alpha:0.2f}.pdf'))
        plt.close()
        pr_df = pd.DataFrame({
            'threshold': res['thresholds'],
            'precisions': precisions,
            'recalls': recalls,
            'w_precisions': res['w_precisions'],
            'w_recalls': res['w_recalls'],
        })
        pr_df.to_pickle(os.path.join(out_dir, f'PR_{ont}_{alpha:0.2f}.pkl'))


if __name__ == '__main__':
    main()
