#!/usr/bin/env python
"""GO-term TEXT embedding: PubMedBERT (BiomedBERT) on the GO definition, reduced to 200-d with PCA.

Two stages, mirroring anc2vec_embed.py (train -> align), because the language model needs
PyTorch/transformers, which must NOT be installed into the TensorFlow environment:

  encode   (env "textembed": numpy + torch + transformers; no pandas / sklearn needed)
           go.obo -> data/text_raw.npz   one 768-d vector per NON-OBSOLETE GO term
  align    (env "deepgoplus-cafa5": numpy + pandas + scikit-learn)
           text_raw.npz -> PCA(200) fitted on ALL non-obsolete GO terms (no protein labels used)
           -> rows of the terms in terms.pkl -> data/label_emb_text.npz   (same format as
           label_emb_anc2vec.npz, so   --head text   works like   --head anc2vec)

Choices made here (all are options, all are written into the output file; log them as thesis
decisions):
  * text field   --field def (default) | name_def | name        ('def' = the definition sentence only)
  * model        microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
                 (the model formerly called "PubMedBERT"; id checked on its Hugging Face page)
  * pooling      --pooling mean (default) | cls                 (mean over tokens, padding excluded)
  * PCA          200 components, fitted on all non-obsolete GO terms, NOT only on the label terms.
                 PCA subtracts the mean vector, so these embeddings are centred, unlike Anc2vec's.
                 'align' prints the same shared-direction diagnostic as for Anc2vec.

  --encoder stub   a bag-of-words hashing "encoder" for TESTING the plumbing only. Never use for results.

Examples
  conda activate textembed
  python text_embed.py encode --go-file data/go.obo --out data/text_raw.npz
  conda activate deepgoplus-cafa5
  python text_embed.py align --raw data/text_raw.npz --terms-file data/terms.pkl --out data/label_emb_text.npz
"""
import argparse
import logging
import os
import sys
import time
import zlib

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

DEFAULT_MODEL = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'
SENTINEL_DIAG_TERMS = ['GO:0003677', 'GO:0005737', 'GO:0006412', 'GO:0016301', 'GO:0008270', 'GO:0005634']


# --------------------------------------------------------------------------- go.obo parsing
def parse_definition(value):
    """'"text with \\"quotes\\"." [GOC:xx]'  ->  'text with "quotes".'   ('' if it cannot be read)."""
    value = value.strip()
    if not value.startswith('"'):
        return ''
    out, i = [], 1
    while i < len(value):
        c = value[i]
        if c == '\\' and i + 1 < len(value):          # OBO escape: \" \\ \n ...
            nxt = value[i + 1]
            out.append({'n': ' ', 't': ' '}.get(nxt, nxt))
            i += 2
            continue
        if c == '"':
            return ''.join(out).strip()
        out.append(c)
        i += 1
    return ''                                          # no closing quote


def parse_obo(path):
    """Return a list of dicts (id, name, def, ns, obsolete, alts) for every [Term] stanza."""
    terms, cur = [], None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('['):
                if cur is not None:
                    terms.append(cur)
                cur = {'id': '', 'name': '', 'def': '', 'ns': '', 'obsolete': False, 'alts': []} \
                    if line == '[Term]' else None
                continue
            if cur is None or not line or line.startswith('!'):
                continue
            key, sep, val = line.partition(': ')
            if not sep:
                continue
            if key == 'id':
                cur['id'] = val.strip()
            elif key == 'name':
                cur['name'] = val.strip()
            elif key == 'namespace':
                cur['ns'] = val.strip()
            elif key == 'def':
                cur['def'] = parse_definition(val)
            elif key == 'is_obsolete':
                cur['obsolete'] = val.strip().lower() == 'true'
            elif key == 'alt_id':
                cur['alts'].append(val.strip())
    if cur is not None:
        terms.append(cur)
    return terms


def term_text(t, field):
    if field == 'name':
        return t['name']
    if field == 'name_def':
        return (t['name'] + '. ' + t['def']).strip() if t['def'] else t['name']
    return t['def'] or t['name']                       # 'def'; fall back to the name if there is no definition


# --------------------------------------------------------------------------- encoders
def stub_encode(texts, dim=768):
    """Deterministic bag-of-words hashing. Only for testing the plumbing."""
    cache = {}

    def vec(w):
        if w not in cache:
            cache[w] = np.random.RandomState(zlib.crc32(w.encode('utf-8')) & 0x7fffffff).normal(size=dim)
        return cache[w]

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, s in enumerate(texts):
        words = ''.join(c.lower() if c.isalnum() else ' ' for c in s).split()
        if words:
            out[i] = np.mean([vec(w) for w in words], axis=0)
    return out


def bert_encode(texts, model_name, pooling, max_length, batch_size, device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logging.info('loading %s on %s (first run downloads about 440 MB)', model_name, device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    lengths = np.array([len(x) for x in tok(texts, add_special_tokens=True, truncation=False)['input_ids']])
    logging.info('token lengths: median %d, 95%% %d, max %d; texts longer than max_length=%d (truncated): %d',
                 int(np.median(lengths)), int(np.percentile(lengths, 95)), int(lengths.max()),
                 max_length, int((lengths > max_length).sum()))
    order = np.argsort(lengths)                         # similar lengths together = little padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for b, start in enumerate(range(0, len(texts), batch_size)):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                      return_tensors='pt').to(device)
            hid = model(**enc).last_hidden_state
            if pooling == 'cls':
                vec = hid[:, 0]
            else:
                m = enc['attention_mask'].unsqueeze(-1).to(hid.dtype)
                vec = (hid * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = vec.float().cpu().numpy()
            if b % 50 == 0:
                logging.info('  encoded %d / %d  (%.0fs)', min(start + batch_size, len(texts)), len(texts),
                             time.time() - t0)
    return out


# --------------------------------------------------------------------------- stage 1
def run_encode(args):
    if os.path.exists(args.out) and not args.force:
        logging.info('%s already exists (use --force to rebuild)', args.out)
        return
    parsed = parse_obo(args.go_file)
    live = [t for t in parsed if t['id'] and not t['obsolete']]
    n_nodef = sum(1 for t in live if not t['def'])
    logging.info('%s: %d [Term] stanzas, %d obsolete (dropped), %d kept, %d without a definition (use the name)',
                 args.go_file, len(parsed), len(parsed) - len(live), len(live), n_nodef)
    texts = [term_text(t, args.field) for t in live]
    if args.limit:
        live, texts = live[:args.limit], texts[:args.limit]
        logging.warning('--limit %d: only for testing', args.limit)
    logging.info('example: %s | %s', live[0]['id'], texts[0][:150])
    if args.encoder == 'stub':
        logging.warning('STUB encoder: plumbing test only, NOT a language model')
        emb, model_name = stub_encode(texts), 'stub'
    else:
        emb, model_name = bert_encode(texts, args.model, args.pooling, args.max_length, args.batch_size,
                                      args.device), args.model
    if not np.isfinite(emb).all():
        sys.exit('non-finite values in the encoder output')
    alt, alt_primary = [], []
    for t in live:
        for a in t['alts']:
            alt.append(a)
            alt_primary.append(t['id'])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, ids=np.array([t['id'] for t in live]), names=np.array([t['name'] for t in live]),
             ns=np.array([t['ns'] for t in live]), emb=emb, alt=np.array(alt), alt_primary=np.array(alt_primary),
             model=model_name, field=args.field, pooling=args.pooling if args.encoder != 'stub' else 'stub')
    logging.info('saved %s  shape %s  (model=%s field=%s pooling=%s)', args.out, emb.shape, model_name,
                 args.field, args.pooling)


# --------------------------------------------------------------------------- stage 2
def run_align(args):
    import pandas as pd
    from sklearn.decomposition import PCA
    z = np.load(args.raw, allow_pickle=False)
    ids = [str(x) for x in z['ids']]
    names, ns, raw = [str(x) for x in z['names']], [str(x) for x in z['ns']], z['emb'].astype(np.float64)
    row = {t: i for i, t in enumerate(ids)}
    for a, p in zip(z['alt'], z['alt_primary']):
        row.setdefault(str(a), row[str(p)])
    model_terms = [str(t) for t in pd.read_pickle(args.terms_file)['terms'].values.flatten()]
    missing = [t for t in model_terms if t not in row]
    if missing:
        sys.exit('%d model terms are not in %s (e.g. %s). Is it the same go.obo that built terms.pkl?'
                 % (len(missing), args.raw, missing[:5]))
    n_alt = sum(1 for t in model_terms if t not in ids)
    if n_alt:
        logging.warning('%d model terms are alternative IDs, mapped to their primary term', n_alt)

    pca = PCA(n_components=args.dim, svd_solver='full', random_state=args.seed)
    pca.fit(raw)                                        # fitted on ALL non-obsolete GO terms
    logging.info('PCA %d -> %d, fitted on %d GO terms; explained variance %.3f',
                 raw.shape[1], args.dim, raw.shape[0], float(pca.explained_variance_ratio_.sum()))
    sel = np.array([row[t] for t in model_terms])
    E = pca.transform(raw[sel]).astype(np.float32)
    if E.shape != (len(model_terms), args.dim) or not np.isfinite(E).all():
        sys.exit('bad embedding matrix %s' % (E.shape,))

    # ---- double-checks printed for the thesis log
    norms = np.linalg.norm(E, axis=1)
    mean_vec = E.mean(0)
    U = E / np.maximum(norms[:, None], 1e-9)
    mean_dir = mean_vec / max(np.linalg.norm(mean_vec), 1e-9)
    n_unique = len({E[i].tobytes() for i in range(len(E))})
    print('\nrows %d | dim %d | mean row norm %.3f | norm of mean vector %.3f | mean cosine to mean direction %.3f'
          % (len(E), E.shape[1], norms.mean(), np.linalg.norm(mean_vec), float((U @ mean_dir).mean())))
    print('(Anc2vec on 2 Nov: 4.32 | 1.08 | 0.257.  random: 4.13 | 0.05 | 0.012)')
    print('identical rows (two terms with the same text): %d of %d terms share a row with another term'
          % (len(E) - n_unique, len(E)))
    sim = U @ U.T
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(1)
    lab_ns = np.array([ns[r] for r in sel])
    same = float((lab_ns[nn] == lab_ns).mean())
    frac = np.array([(lab_ns == k).mean() for k in set(lab_ns)])
    print('nearest neighbour (cosine, among label terms) is in the same sub-ontology: %.3f   (chance level %.3f)'
          % (same, float((frac ** 2).sum())))
    pos = {t: i for i, t in enumerate(model_terms)}
    for g in SENTINEL_DIAG_TERMS:
        if g in pos:
            top = np.argsort(-sim[pos[g]])[:5]
            print('  %s %-28s -> %s' % (g, names[row[g]][:28], '; '.join(names[sel[j]][:30] for j in top)))
    print('Judge the neighbours yourself: they should be related by meaning (e.g. other kinases for '
          '"kinase activity"). Random-looking neighbours = something is wrong.\n')

    np.savez(args.out, terms=np.array(model_terms), emb=E, kind='text', model=str(z['model']),
             field=str(z['field']), pooling=str(z['pooling']), pca_explained=float(pca.explained_variance_ratio_.sum()))
    logging.info('saved %s %s (model=%s field=%s pooling=%s)', args.out, E.shape, z['model'], z['field'], z['pooling'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    e = sub.add_parser('encode')
    e.add_argument('--go-file', default='data/go.obo')
    e.add_argument('--out', default='data/text_raw.npz')
    e.add_argument('--field', choices=['def', 'name_def', 'name'], default='def')
    e.add_argument('--model', default=DEFAULT_MODEL)
    e.add_argument('--pooling', choices=['mean', 'cls'], default='mean')
    e.add_argument('--max-length', type=int, default=256)
    e.add_argument('--batch-size', type=int, default=64)
    e.add_argument('--device', default='auto', help='auto | cpu | cuda')
    e.add_argument('--encoder', choices=['bert', 'stub'], default='bert')
    e.add_argument('--limit', type=int, default=0, help='testing only: encode the first N terms')
    e.add_argument('--force', action='store_true')
    a = sub.add_parser('align')
    a.add_argument('--raw', default='data/text_raw.npz')
    a.add_argument('--terms-file', default='data/terms.pkl')
    a.add_argument('--out', default='data/label_emb_text.npz')
    a.add_argument('--dim', type=int, default=200)
    a.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    (run_encode if args.stage == 'encode' else run_align)(args)


if __name__ == '__main__':
    main()
