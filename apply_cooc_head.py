#!/usr/bin/env python
"""One-time patch: let the existing scripts accept   --head cooc   (like --head text).

Run AFTER apply_text_head.py (it expects the 'text' version of each line).
Edits, in place, only these four files (backups go to backup_before_cooc/):
  deepgoplus.py  pilot_head.py  run_head_variant.sh  pilot_summary.py  collect_results.py
Every replacement must match exactly once, otherwise NOTHING is written. Running it twice is safe.

Run from the project folder:   python apply_cooc_head.py
"""
import os
import shutil
import sys

CH_OLD = "ck.Choice(['dense', 'anc2vec', 'random', 'text'])"
CH_NEW = "ck.Choice(['dense', 'anc2vec', 'random', 'text', 'cooc'])"
EDITS = {
    'deepgoplus.py': [(CH_OLD, CH_NEW)],
    'pilot_head.py': [(CH_OLD, CH_NEW)],
    'run_head_variant.sh': [
        ('[[ "$HEAD" == "anc2vec" || "$HEAD" == "random" || "$HEAD" == "text" ]] || { echo "Usage: bash run_head_variant.sh anc2vec|random|text"; exit 1; }',
         '[[ "$HEAD" == "anc2vec" || "$HEAD" == "random" || "$HEAD" == "text" || "$HEAD" == "cooc" ]] || { echo "Usage: bash run_head_variant.sh anc2vec|random|text|cooc"; exit 1; }'),
    ],
    'pilot_summary.py': [("('dense', 'random', 'anc2vec', 'text')", "('dense', 'random', 'anc2vec', 'text', 'cooc')")],
    'collect_results.py': [
        ("    ('Text head, hybrid',            'text_norm_prior_hybrid_{o}.txt'),\n",
         "    ('Text head, hybrid',            'text_norm_prior_hybrid_{o}.txt'),\n"
         "    ('Cooc head, CNN-only',          'cooc_norm_prior_cnn_only_{o}.txt'),\n"
         "    ('Cooc head, hybrid',            'cooc_norm_prior_hybrid_{o}.txt'),\n"),
    ],
}


def main():
    new = {}
    for fn, pairs in EDITS.items():
        if not os.path.exists(fn):
            sys.exit('missing %s: run this from the project folder' % fn)
        src = open(fn, encoding='utf-8').read()
        for old, repl in pairs:
            if repl in src:
                print('%-22s already patched' % fn)
                continue
            n = src.count(old)
            if n != 1:
                sys.exit('%s: expected 1 match, found %d for:\n  %s\nNothing was changed. Send me this message.'
                         % (fn, n, old))
            src = src.replace(old, repl)
            new[fn] = src
    if not new:
        print('Nothing to do.')
        return
    os.makedirs('backup_before_cooc', exist_ok=True)
    for fn, src in new.items():
        shutil.copy2(fn, os.path.join('backup_before_cooc', fn))
        with open(fn, 'w', encoding='utf-8', newline='\n') as f:
            f.write(src)
        print('%-22s patched (backup in backup_before_cooc/)' % fn)


if __name__ == '__main__':
    main()
