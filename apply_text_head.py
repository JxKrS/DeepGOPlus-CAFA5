#!/usr/bin/env python
"""One-time patch: let the existing scripts accept   --head text   (like --head anc2vec).

Edits, in place, only these four files (backups go to backup_before_text/):
  deepgoplus.py  pilot_head.py  run_head_variant.sh  pilot_summary.py
Every replacement must match exactly once, otherwise NOTHING is written. Running it twice is safe.

Run from the project folder:   python apply_text_head.py
"""
import os
import shutil
import sys

EDITS = {
    'deepgoplus.py': [
        ("ck.Choice(['dense', 'anc2vec', 'random'])", "ck.Choice(['dense', 'anc2vec', 'random', 'text'])"),
    ],
    'pilot_head.py': [
        ("ck.Choice(['dense', 'anc2vec', 'random'])", "ck.Choice(['dense', 'anc2vec', 'random', 'text'])"),
    ],
    'run_head_variant.sh': [
        ('[[ "$HEAD" == "anc2vec" || "$HEAD" == "random" ]] || { echo "Usage: bash run_head_variant.sh anc2vec|random"; exit 1; }',
         '[[ "$HEAD" == "anc2vec" || "$HEAD" == "random" || "$HEAD" == "text" ]] || { echo "Usage: bash run_head_variant.sh anc2vec|random|text"; exit 1; }'),
    ],
    'pilot_summary.py': [
        ("('dense', 'random', 'anc2vec')", "('dense', 'random', 'anc2vec', 'text')"),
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
                sys.exit('%s: expected 1 match, found %d for:\n  %s\nNothing was changed. '
                         'Send me this message.' % (fn, n, old))
            src = src.replace(old, repl)
            new[fn] = src
    if not new:
        print('Nothing to do.')
        return
    os.makedirs('backup_before_text', exist_ok=True)
    for fn, src in new.items():
        shutil.copy2(fn, os.path.join('backup_before_text', fn))
        with open(fn, 'w', encoding='utf-8', newline='\n') as f:
            f.write(src)
        print('%-22s patched (backup in backup_before_text/)' % fn)


if __name__ == '__main__':
    main()
