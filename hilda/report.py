"""Aggregate scored results into per system x dataset x length bucket tables with document-bootstrap CIs.

Input rows are JSON lines holding the output of hilda.metrics.score plus `system`, `doc_id`,
`source` and `length_bucket`, as hilda.run writes them. Missing ones count as 'all'.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from hilda.metrics import first_focus_precision

COLUMNS = (
    ('accuracy', 'correct'), ('em', 'em'), ('f1', 'f1'), ('evidence_recall', 'evidence_recall'),
    ('attended_decode', 'attended_decode'), ('savings_vs_full', 'savings_vs_full'),
    ('share_global', 'share_global'), ('protocol', 'followed_protocol'), ('fallback', 'used_global'),
    ('invalid_refs', 'invalid_refs'), ('generated', 'n_generated'), ('runaway', 'runaway'),
    ('first_focus_precision', 'first_focus_precision'),
)
INTEGER_COLUMNS = {'attended_decode', 'generated'}
N_BOOT = 1000


def load_rows(paths: list[str]) -> list[dict]:
    rows = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            with open(path, encoding='utf-8') as f:
                rows += [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r['runaway'] = float(r.get('stop_reason') in ('loop', 'max_tokens'))
        r['first_focus_precision'] = first_focus_precision(r.get('tag_events', []), r.get('gold_chunks'))
    return rows


def _value(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None and key.startswith('share_'):
        return 0.0
    return None if v is None else float(v)


def bootstrap_mean(rows: list[dict], key: str, n_boot: int, rng: np.random.Generator):
    """Mean of `key` over rows with a percentile CI from resampling whole documents."""
    per_doc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _value(r, key)
        if v is not None:
            per_doc[r['doc_id']].append(v)
    if not per_doc:
        return None, None, None
    sums = np.array([sum(v) for v in per_doc.values()])
    counts = np.array([len(v) for v in per_doc.values()])
    mean = sums.sum() / counts.sum()
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(mean), float(lo), float(hi)


def aggregate(rows: list[dict], n_boot: int = N_BOOT, seed: int = 0) -> list[dict]:
    """One record per (dataset, bucket, system); 'all' pools a dimension."""
    rng = np.random.default_rng(seed)
    share_keys = sorted({k for r in rows for k in r if k.startswith('share_')})
    metrics = [*COLUMNS, *((k, k) for k in share_keys if k != 'share_global')]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        ds, bk = r.get('source', 'all'), r.get('length_bucket', 'all')
        for d in {ds, 'all'}:
            for b in {bk, 'all'}:
                groups[(d, b, r['system'])].append(r)
    out = []
    for (dataset, bucket, system), grp in sorted(groups.items()):
        rec = dict(dataset=dataset, bucket=bucket, system=system, n=len(grp),
                   n_docs=len({r['doc_id'] for r in grp}))
        for name, key in metrics:
            rec[name], rec[f'{name}_lo'], rec[f'{name}_hi'] = bootstrap_mean(grp, key, n_boot, rng)
        out.append(rec)
    return out


def _cell(rec: dict, name: str) -> str:
    if rec[name] is None:
        return 'n/a'
    if name in INTEGER_COLUMNS:
        return f"{rec[name]:.0f} [{rec[f'{name}_lo']:.0f}, {rec[f'{name}_hi']:.0f}]"
    return f"{rec[name]:.3f} [{rec[f'{name}_lo']:.3f}, {rec[f'{name}_hi']:.3f}]"


def to_markdown(records: list[dict]) -> str:
    names = [n for n, _ in COLUMNS]
    head = ['dataset', 'bucket', 'system', 'n', 'docs', *names]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    for r in records:
        cells = [r['dataset'], r['bucket'], r['system'], str(r['n']), str(r['n_docs']), *(_cell(r, n) for n in names)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def write_csv(records: list[dict], path: str) -> None:
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def plot(records: list[dict], out: str) -> list[str]:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pooled = [r for r in records if r['bucket'] == 'all']
    datasets = sorted({r['dataset'] for r in pooled} - {'all'}) or ['all']
    systems = sorted({r['system'] for r in pooled})
    colors = {s: plt.get_cmap('tab10')(i) for i, s in enumerate(systems)}
    markers = dict(zip(datasets, 'osD^v'))
    sel = [r for r in pooled if r['dataset'] in datasets and r['accuracy'] is not None]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for r in sel:
        ax.errorbar(r['attended_decode'], r['accuracy'],
                    xerr=[[r['attended_decode'] - r['attended_decode_lo']], [r['attended_decode_hi'] - r['attended_decode']]],
                    yerr=[[r['accuracy'] - r['accuracy_lo']], [r['accuracy_hi'] - r['accuracy']]],
                    color=colors[r['system']], marker=markers[r['dataset']], capsize=3, linestyle='none')
    ax.set_xlabel('mean attended decode tokens per question')
    ax.set_ylabel('accuracy')
    handles = [plt.Line2D([], [], color=colors[s], marker='o', linestyle='none', label=s) for s in systems]
    if len(datasets) > 1:
        handles += [plt.Line2D([], [], color='gray', marker=markers[d], linestyle='none', label=d) for d in datasets]
    ax.legend(handles=handles, fontsize=8)
    fig.tight_layout()
    acc_path = f'{out}_accuracy_vs_tokens.png'
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)

    both = {r['system']: r for r in pooled if r['dataset'] == 'all'}
    modes = sorted(k[:-3] for k in next(iter(both.values())) if k.startswith('share_') and k.endswith('_lo'))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bottom = np.zeros(len(both))
    for i, mode in enumerate(modes):
        vals = np.array([both[s][mode] or 0.0 for s in both])
        ax.bar(list(both), vals, bottom=bottom, label=mode.removeprefix('share_'), color=plt.get_cmap('tab10')(i))
        bottom += vals
    ax.set_ylabel('share of attended decode tokens')
    ax.legend(fontsize=8)
    fig.tight_layout()
    share_path = f'{out}_mode_share.png'
    fig.savefig(share_path, dpi=150)
    plt.close(fig)
    return [acc_path, share_path]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('results', nargs='+', help='scored result .jsonl files (globs allowed)')
    ap.add_argument('--out', default='results/summary', help='output prefix')
    ap.add_argument('--boot', type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    rows = load_rows(args.results)
    if not rows:
        sys.exit('no result rows found')
    records = aggregate(rows, args.boot)
    import os

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(f'{args.out}.md', 'w', encoding='utf-8') as f:
        f.write(to_markdown(records))
    write_csv(records, f'{args.out}.csv')
    plot(records, args.out)


if __name__ == '__main__':
    main()
