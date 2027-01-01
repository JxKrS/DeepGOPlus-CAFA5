#!/usr/bin/env python
"""Convert CAFA 5 raw inputs into clean-room DataFrames with strict 2-relation GO closure.

  python cafa5_to_pandas.py train   # Kaggle train_sequences.fasta + train_terms.tsv -> data/train_data.pkl
  python cafa5_to_pandas.py test    # Kaggle testsuperset.fasta + CAFA 5 eval ground truth
                                    #   -> data/test_data.pkl (+ exact ID & sequence deduplication)

Clean-room guarantees (MED-01, LOW-03):
  * Strict 2-relation GO True-Path propagation (`is_a` and `part_of` ONLY; zero regulatory edges).
  * Explicit `term_id not in go.ont` validation before ancestor lookup so unknown/obsolete GO IDs
    are accurately counted and logged (fixing the dead `except KeyError` check).
"""

import logging

import click as ck
import pandas as pd

from utils import Ontology

logging.basicConfig(
    level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def read_fasta_simple(path):
    """Return (headers, sequences). Header = text after '>' (whole line)."""
    headers, seqs = [], []
    header, chunks = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if header is not None:
                    headers.append(header)
                    seqs.append(''.join(chunks))
                header, chunks = line[1:], []
            else:
                chunks.append(line)
    if header is not None:
        headers.append(header)
        seqs.append(''.join(chunks))
    return headers, seqs


def id_candidates(header):
    """Possible IDs for a FASTA header, most specific first."""
    token = header.split()[0]
    parts = token.split('|')
    if len(parts) >= 3:
        return [token, parts[1], parts[2]]
    return [token]


def bare_id(x):
    """'sp|A0A0C5B5G6|MOTSC_HUMAN' -> 'A0A0C5B5G6'; plain IDs are returned unchanged."""
    x = x.strip()
    parts = x.split('|')
    return parts[1] if len(parts) >= 3 else x


def taxon_of(header):
    """Taxon ID from 'OX=9606' (train style) or a second numeric token (test style)."""
    fields = header.split()
    for fld in fields:
        if fld.startswith('OX='):
            return fld[3:]
    if len(fields) >= 2 and fields[1].isdigit():
        return fields[1]
    return ''


def propagate(go, terms, missing, missing_occurrences=None):
    """Union of strict 2-relation (`is_a` + `part_of`) ancestors of all terms.

    Explicitly tests `term_id not in go.ont` before `go.get_anchestors(term_id)` (LOW-03 fix).
    """
    out = set()
    for t in terms:
        if t not in go.ont:
            missing.add(t)
            if missing_occurrences is not None:
                missing_occurrences[0] += 1
            continue
        out |= go.get_anchestors(t)
    return sorted(out)


def build_df(ids, headers, seqs, annots, go, is_target):
    missing = set()
    missing_occurrences = [0]
    rows = {k: [] for k in [
        'proteins', 'accessions', 'sequences', 'annotations', 'interpros',
        'orgs', 'exp_annotations', 'prop_annotations', 'cafa_target']}
    for pid, header, seq in zip(ids, headers, seqs):
        terms = sorted(set(annots[pid]))
        prop = propagate(go, terms, missing, missing_occurrences)
        if not prop:
            continue
        rows['proteins'].append(pid)
        rows['accessions'].append(pid)
        rows['sequences'].append(seq)
        rows['annotations'].append(terms)
        rows['interpros'].append([])
        rows['orgs'].append(taxon_of(header))
        rows['exp_annotations'].append(terms)
        rows['prop_annotations'].append(prop)
        rows['cafa_target'].append(is_target)
    if missing:
        logging.warning(
            '%d distinct unknown/obsolete GO terms (%d occurrences) not found in %s (skipped), e.g. %s',
            len(missing), missing_occurrences[0], getattr(go, 'filename', 'GO file'),
            sorted(missing)[:5])
    else:
        logging.info('Unknown/obsolete GO term check: 0 unknown GO IDs encountered.')
    return pd.DataFrame(rows)


@ck.group()
def cli():
    pass


@cli.command()
@ck.option('--go-file', default='data/go.obo', help='GO file (OBO)')
@ck.option('--fasta', default='data/train_sequences.fasta')
@ck.option('--terms-file', default='data/train_terms.tsv',
           help='Kaggle train_terms.tsv (EntryID, term, aspect)')
@ck.option('--out-file', default='data/train_data.pkl')
@ck.option('--include-regulates', is_flag=True, default=False,
           help='Diagnostic opt-in only: traverse regulatory edges (default False = strict is_a+part_of)')
def train(go_file, fasta, terms_file, out_file, include_regulates):
    logging.info('Loading GO ontology (%s): %s',
                 '5-rel diagnostic' if include_regulates else 'strict 2-rel is_a+part_of', go_file)
    go = Ontology(go_file, with_rels=True, include_regulates=include_regulates)

    logging.info('Loading annotations: %s', terms_file)
    tsv = pd.read_csv(terms_file, sep='\t', dtype=str)
    annots = tsv.groupby('EntryID')['term'].apply(list).to_dict()
    logging.info('Annotated proteins in TSV: %d (%d annotation rows)',
                 len(annots), len(tsv))

    logging.info('Loading sequences: %s', fasta)
    headers, seqs = read_fasta_simple(fasta)
    logging.info('Sequences in FASTA: %d', len(headers))

    ids, kept_h, kept_s, matched = [], [], [], set()
    for header, seq in zip(headers, seqs):
        pid = next((c for c in id_candidates(header) if c in annots), None)
        if pid is None or pid in matched:
            continue
        matched.add(pid)
        ids.append(pid)
        kept_h.append(header)
        kept_s.append(seq)
    logging.info('Matched proteins (sequence + annotation): %d', len(ids))
    logging.info('Sequences without annotations: %d', len(headers) - len(ids))
    logging.info('Annotated IDs without a sequence: %d', len(annots) - len(ids))
    if len(ids) == 0:
        raise SystemExit('No protein matched: check the FASTA header format.')

    df = build_df(ids, kept_h, kept_s, annots, go, is_target=False)
    df.to_pickle(out_file)
    logging.info('Saved %d proteins to %s', len(df), out_file)


def read_eval(path):
    """Read a CAFA 5 ground-truth TSV and auto-detect protein ID and GO-term columns."""
    with open(path) as f:
        first = f.readline().rstrip('\n').split('\t')
    has_header = not any(x.startswith('GO:') for x in first)
    df = pd.read_csv(path, sep='\t', header=0 if has_header else None, dtype=str)
    sample = df.head(1000)
    term_col = next(
        (c for c in df.columns
         if sample[c].astype(str).str.startswith('GO:').mean() > 0.99), None)
    if term_col is None:
        raise SystemExit('Could not find a GO term column in %s' % path)
    id_col = next(c for c in df.columns if c != term_col)
    logging.info('Eval file layout: header=%s, columns=%s, id column=%r, term column=%r',
                 has_header, list(df.columns), id_col, term_col)
    return df, id_col, term_col


@cli.command()
@ck.option('--go-file', default='data/go.obo')
@ck.option('--fasta', default='data/testsuperset.fasta',
           help='Kaggle CAFA 5 test superset (sequences of candidate targets)')
@ck.option('--eval-file',
           default='data/cafa5_eval/eval_terms_no_knowledge_2025_03.tsv',
           help='CAFA 5 ground truth (protein, GO term)')
@ck.option('--train-file', default='data/train_data.pkl',
           help='Full train+val DataFrame, used for exact ID and exact-sequence deduplication')
@ck.option('--out-file', default='data/test_data.pkl')
@ck.option('--ids-file', default='data/test_ids.txt')
@ck.option('--keep-overlap', is_flag=True,
           help='Keep test proteins that are also in training (by ID or exact sequence)')
@ck.option('--include-regulates', is_flag=True, default=False,
           help='Diagnostic opt-in only: traverse regulatory edges (default False = strict is_a+part_of)')
def test(go_file, fasta, eval_file, train_file, out_file, ids_file, keep_overlap, include_regulates):
    logging.info('Loading GO ontology (%s): %s',
                 '5-rel diagnostic' if include_regulates else 'strict 2-rel is_a+part_of', go_file)
    go = Ontology(go_file, with_rels=True, include_regulates=include_regulates)

    ev, id_col, term_col = read_eval(eval_file)
    ev[id_col] = ev[id_col].map(bare_id)
    truth = ev.groupby(id_col)[term_col].apply(list).to_dict()
    logging.info('Ground-truth proteins: %d (%d annotation rows)', len(truth), len(ev))

    headers, seqs = read_fasta_simple(fasta)
    logging.info('Sequences in test superset: %d', len(headers))
    ids, kept_h, kept_s, seen = [], [], [], set()
    for header, seq in zip(headers, seqs):
        pid = next((c for c in id_candidates(header) if c in truth), None)
        if pid is None or pid in seen:
            continue
        seen.add(pid)
        ids.append(pid)
        kept_h.append(header)
        kept_s.append(seq)
    logging.info('Ground-truth proteins found in test superset: %d of %d',
                 len(ids), len(truth))
    if len(ids) < 0.9 * len(truth):
        absent = sorted(set(truth) - seen)[:5]
        raise SystemExit(
            'Fewer than 90%% of ground-truth proteins have a sequence (e.g. missing: %s).' % absent)

    train_df = pd.read_pickle(train_file)
    train_ids = set(train_df['proteins'])
    train_seqs = set(train_df['sequences'])
    keep = []
    n_id = n_seq = 0
    for i, (pid, seq) in enumerate(zip(ids, kept_s)):
        same_id, same_seq = pid in train_ids, seq in train_seqs
        n_id += same_id
        n_seq += same_seq
        if keep_overlap or not (same_id or same_seq):
            keep.append(i)
    logging.info('LEAKAGE CHECK: %d test proteins share an ID with training, '
                 '%d have an exact-duplicate training sequence', n_id, n_seq)
    if not keep_overlap:
        logging.info('Dropped %d overlapping proteins from the test set; %d remain',
                     len(ids) - len(keep), len(keep))
    ids = [ids[i] for i in keep]
    kept_h = [kept_h[i] for i in keep]
    kept_s = [kept_s[i] for i in keep]

    df = build_df(ids, kept_h, kept_s, truth, go, is_target=True)
    df = df.sort_values('proteins').reset_index(drop=True)
    if not keep_overlap:
        assert not (set(df['proteins']) & train_ids), 'Train/test protein ID overlap!'
        assert not (set(df['sequences']) & train_seqs), 'Train/test exact sequence overlap!'
    df.to_pickle(out_file)
    with open(ids_file, 'w') as f:
        f.write('\n'.join(df['proteins']) + '\n')
    logging.info('Saved %d test proteins to %s (IDs in %s)', len(df), out_file, ids_file)


if __name__ == '__main__':
    cli()
