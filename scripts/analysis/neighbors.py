"""The quick map with zero, one and two neighbors per side, against DA and full attention.

    python scripts/analysis/neighbors.py results/study17-*.jsonl results/study19-*.jsonl \
        results/study22-*.jsonl results/study23-*.jsonl

Uses the questions that all five systems answered. A quick answer that shows trouble or says the text lacks
the fact is answered again by the logged full-attention row, and both answers are charged. Accuracy, reads,
generated tokens and modeled time come with 95% intervals from resampling whole documents.
"""
import sys

import numpy as np

from common import document_sums, interval, modeled_seconds, needs_retry, paired

SYSTEMS = ('full', 'da', 'quick_flat', 'quick_reach1', 'quick_reach2')
RIGHT, READS, TOKENS, SECONDS, RETRIES = range(5)


def outcome(rows, system):
    first = rows[system]
    retry = system.startswith('quick') and needs_retry(first)
    attempts = [first, rows['full']] if retry else [first]
    reads = sum(a['total_reads'] for a in attempts)
    tokens = sum(a['n_generated'] for a in attempts)
    return attempts[-1]['right'], reads, tokens, modeled_seconds(tokens, reads), float(retry)


def main(argv=None):
    by = paired(sys.argv[1:] if argv is None else argv, SYSTEMS)
    ungraded = sum(r['question_kind'] == 'long' and not r['judged'] for rows in by.values() for r in rows.values())
    sums, counts, draws = document_sums(by, lambda rows: [outcome(rows, s) for s in SYSTEMS])
    total, boot, n_boot = sums.sum(axis=0), sums[draws].sum(axis=1), counts[draws].sum(axis=1)
    chunks = np.mean([rows['full']['n_chunks'] for rows in by.values()])
    print(f'{len(by)} questions, {len(counts)} documents, {chunks:.1f} chunks per question\'s document, '
          f'{ungraded} free-text rows without a judge grade')
    print(f'{"system":13s} right  accuracy               reads/full          tokens/full  time/full           time/DA             retries  chunks open')
    for i, system in enumerate(SYSTEMS):
        acc = interval(boot[:, i, RIGHT] / n_boot)
        reads = interval(boot[:, i, READS] / boot[:, 0, READS])
        time_full = interval(boot[:, i, SECONDS] / boot[:, 0, SECONDS])
        time_da = interval(boot[:, i, SECONDS] / boot[:, 1, SECONDS])
        opened = np.mean([len(set(rows[system]['focused_chunks'])) for rows in by.values()]) if system.startswith('quick') else float('nan')
        print(f'{system:13s} {total[i, RIGHT]:4.0f}   {total[i, RIGHT] / len(by):.3f} [{acc[0]:.3f}, {acc[1]:.3f}]   '
              f'{total[i, READS] / total[0, READS]:.2f} [{reads[0]:.2f}, {reads[1]:.2f}]   {total[i, TOKENS] / total[0, TOKENS]:.2f}         '
              f'{total[i, SECONDS] / total[0, SECONDS]:.2f} [{time_full[0]:.2f}, {time_full[1]:.2f}]   '
              f'{total[i, SECONDS] / total[1, SECONDS]:.2f} [{time_da[0]:.2f}, {time_da[1]:.2f}]   {total[i, RETRIES]:4.0f}     {opened:.2f}')
    for a, b in ((4, 1), (4, 2), (4, 0), (3, 1)):
        low, high = interval((boot[:, a, RIGHT] - boot[:, b, RIGHT]) / n_boot)
        print(f'{SYSTEMS[a]} against {SYSTEMS[b]}: {(total[a, RIGHT] - total[b, RIGHT]) / len(by):+.3f} [{low:+.3f}, {high:+.3f}]')


if __name__ == '__main__':
    main()
