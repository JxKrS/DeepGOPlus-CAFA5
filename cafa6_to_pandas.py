#!/usr/bin/env python

import pandas as pd
from utils import Ontology, read_fasta
import logging

logging.basicConfig(level=logging.INFO)


def main():
    # File paths are hardcoded here to avoid any click or CLI arguments
    go_file = 'data/go.obo'
    train_sequences_file = 'data/train_sequences.fasta'
    train_annotations_file = 'data/train_terms.tsv'
    out_file = 'data/swissprot.pkl'

    logging.info('Loading GO ontology...')
    go = Ontology(go_file, with_rels=True)

    logging.info('Loading CAFA 6 training annotations...')
    train_annots = {}
    with open(train_annotations_file, 'r', encoding='utf-8') as f:
        header = f.readline()  # Skip header
        for line in f:
            it = line.strip().split('\t')
            if len(it) < 2:
                continue
            prot_id, go_id = it[0], it[1]
            if prot_id not in train_annots:
                train_annots[prot_id] = []
            train_annots[prot_id].append(go_id)

    logging.info('Loading CAFA 6 training sequences...')
    info, seqs = read_fasta(train_sequences_file)

    proteins = []
    accessions = []
    sequences = []
    exp_annotations = []
    prop_annotations = []
    interpros = []
    orgs = []
    cafa_target = []

    matched_count = 0
    for prot_info, sequence in zip(info, seqs):
        raw_header = prot_info.split()[0]  # e.g., sp|A0A0C5B5G6|MOTSC_HUMAN
        parts = raw_header.split('|')
        ac_id = parts[1] if len(parts) >= 2 else None
        entry_name = parts[2] if len(parts) >= 3 else None

        # Match ID against train_terms.tsv keys
        matched_id = None
        for candidate in [raw_header, ac_id, entry_name]:
            if candidate and candidate in train_annots:
                matched_id = candidate
                break

        if matched_id:
            annots = train_annots[matched_id]
            proteins.append(matched_id)
            accessions.append(matched_id)
            sequences.append(sequence)
            exp_annotations.append(annots)

            # Propagate annotations to include ontology ancestors (stored strictly as a LIST)
            annot_set = set()
            for go_id in annots:
                annot_set |= go.get_anchestors(go_id)
            prop_annotations.append(list(annot_set))

            interpros.append([])
            orgs.append('9606')
            cafa_target.append(True)
            matched_count += 1

    logging.info(f'Successfully matched {matched_count} proteins.')

    # Build DataFrame matching exact uni2pandas.py schema
    df = pd.DataFrame({
        'proteins': proteins,
        'accessions': accessions,
        'sequences': sequences,
        'annotations': exp_annotations,
        'interpros': interpros,
        'orgs': orgs,
        'exp_annotations': exp_annotations,
        'prop_annotations': prop_annotations,  # Guaranteed to be lists
        'cafa_target': cafa_target
    })

    df.to_pickle(out_file)
    logging.info(f'Successfully saved DataFrame to {out_file} with {len(df)} rows.')


if __name__ == '__main__':
    main()
