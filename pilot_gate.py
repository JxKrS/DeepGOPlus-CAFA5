#!/usr/bin/env python
"""Strict go / no-go check on pilot results, used by overnight.sh before a long training run.

For every given pilot label, the head must satisfy ALL of:
  1. last-epoch val loss  <  prior floor            (it learned something beyond term frequencies)
  2. train loss never rises from one epoch to the next (tolerance 1e-4)
  3. val loss does not rise in the last epoch          (tolerance 1e-4)

These rules were proposed on 2 Nov after the 'val <= 1.10 x dense' rule of pilot_summary.py turned out
to be too lenient (a head that only predicts term frequencies passes it). The thresholds are
heuristics fixed BEFORE seeing the new runs; with 3 epochs and one seed per label this is a
stability screen, not evidence that the embedding helps.

Usage:  python pilot_gate.py HEAD LABEL [LABEL ...] [--root pilot]
Exit code 0 = every available label passes (at least one must exist), 1 = otherwise.
"""
import argparse
import json
import math
import os
import sys

TOL = 1e-4


def check(res):
    reasons = []
    tl, vl, floor = res['train_loss'], res['val_loss'], res['prior_floor']
    if not all(math.isfinite(x) for x in tl + vl):
        return ['non-finite loss']
    if not vl[-1] < floor:
        reasons.append('last val %.4f is not below the prior floor %.4f' % (vl[-1], floor))
    rises = [i + 2 for i in range(len(tl) - 1) if tl[i + 1] > tl[i] + TOL]   # 1-based epoch where it rose
    if rises:
        reasons.append('train loss rises into epoch(s) %s (%s)' % (rises, ' '.join('%.4f' % x for x in tl)))
    if len(vl) > 1 and vl[-1] > vl[-2] + TOL:
        reasons.append('val loss rises in the last epoch (%.4f -> %.4f)' % (vl[-2], vl[-1]))
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head')
    ap.add_argument('labels', nargs='+')
    ap.add_argument('--root', default='pilot')
    a = ap.parse_args()
    seen, ok = 0, True
    for lab in a.labels:
        p = os.path.join(a.root, lab, a.head, 'result.json')
        if not os.path.exists(p):
            print('  %-24s %-8s no result (skipped)' % (lab, a.head))
            continue
        seen += 1
        why = check(json.load(open(p)))
        print('  %-24s %-8s %s' % (lab, a.head, 'PASS' if not why else 'FAIL: ' + '; '.join(why)))
        ok = ok and not why
    if seen == 0:
        print('  no pilot result found for head %s' % a.head)
    sys.exit(0 if (seen > 0 and ok) else 1)


if __name__ == '__main__':
    main()
