#!/usr/bin/env python
"""Print the pilot table for one setting (label) and apply the pass rule fixed in advance.

Rule of thumb (decided BEFORE looking at the numbers; it is a heuristic, not a statistical test):
  PASS  = last-epoch val_loss <= 1.10 x the dense head's last-epoch val_loss under the same budget
          AND the last-epoch train loss is below the first-epoch train loss.
  FAIL  = otherwise.
The dense head is read from pilot/<label>/dense, or from pilot/step0/dense if it was not rerun.
"""
import json
import os
import sys

import click as ck


def load(path):
    p = os.path.join(path, 'result.json')
    return json.load(open(p)) if os.path.exists(p) else None


@ck.command()
@ck.argument('label')
@ck.option('--root', default='pilot')
def main(label, root):
    base = os.path.join(root, label)
    heads = [h for h in ('dense', 'random', 'anc2vec', 'text', 'cooc') if load(os.path.join(base, h))]
    if not heads:
        sys.exit('no result.json under %s' % base)
    res = {h: load(os.path.join(base, h)) for h in heads}
    dense = res.get('dense') or load(os.path.join(root, 'step0', 'dense'))
    any_r = next(iter(res.values()))
    print('Pilot "%s": %d train / %d valid proteins, %d epochs x %d steps, batch %d' % (
        label, any_r['n_train'], any_r['n_valid'], any_r['epochs'], any_r['steps_per_epoch'], any_r['batch_size']))
    print('prior floor on this validation subset: %.5f   (a head must get below this to have learned anything)\n'
          % any_r['prior_floor'])
    hdr = '%-8s %-26s %-26s %-9s %-24s' % ('head', 'train loss / epoch', 'val loss / epoch', 'val@0', 'preds>0.99 | <0.01 (end)')
    print(hdr); print('-' * len(hdr))
    for h, r in res.items():
        print('%-8s %-26s %-26s %-9.4f %.3f | %.3f' % (
            h, ' '.join('%.4f' % x for x in r['train_loss']), ' '.join('%.4f' % x for x in r['val_loss']),
            r['val_loss_before_training'], r['preds_after_training']['frac_pred_above_0.99'],
            r['preds_after_training']['frac_pred_below_0.01']))
    print('\nverdict (rule above):')
    if dense is None:
        print('  no dense control found: run the dense head under the same setting first'); return
    for h, r in res.items():
        if h == 'dense':
            continue
        ok_val = r['val_loss'][-1] <= 1.10 * dense['val_loss'][-1]
        ok_trn = r['train_loss'][-1] < r['train_loss'][0]
        print('  %-8s val %.4f vs 1.10 x dense %.4f -> %s | train falling -> %s | => %s' % (
            h, r['val_loss'][-1], 1.10 * dense['val_loss'][-1], 'ok' if ok_val else 'NO',
            'ok' if ok_trn else 'NO', 'PASS' if ok_val and ok_trn else 'FAIL'))


if __name__ == '__main__':
    main()
