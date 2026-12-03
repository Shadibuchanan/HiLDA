"""Fit answer time as seconds per generated token plus seconds per attended read.

    python scripts/analysis/time_model.py results/study17-*.jsonl

Least squares over the full-attention evaluation rows, with no intercept. The two rates are the constants in
`common.py`, which the other scripts use to compare systems whose rows were logged on different GPUs.
"""
import sys

import numpy as np

from common import load


def main(argv=None):
    rows = [r for r in load(sys.argv[1:] if argv is None else argv)
            if r['system'] == 'full' and r.get('phase', 'heldout') == 'heldout']
    if not rows:
        sys.exit('no full-attention rows matched')
    x = np.array([[r['n_generated'], r['total_reads']] for r in rows], dtype=float)
    y = np.array([r['wall_seconds'] for r in rows])
    (per_token, per_read), *_ = np.linalg.lstsq(x, y, rcond=None)
    predicted = x @ [per_token, per_read]
    r2 = 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f'{len(rows)} full-attention rows: seconds = {per_token:.4f} per generated token + {per_read * 1e9:.2f}e-9 per attended read, R2 {r2:.3f}')
    print(f'share of full-attention time on attended reads: {(x[:, 1] * per_read).sum() / predicted.sum():.2f}')


if __name__ == '__main__':
    main()
