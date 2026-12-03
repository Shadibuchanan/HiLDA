"""Whether the quick map opened the chunks that hold the evidence, and what opening neighbors would add.

    python scripts/analysis/evidence.py results/study17-*.jsonl results/study19-*.jsonl \
        results/study20-*.jsonl results/study21-*.jsonl

Reads logged rows only and runs no model. It reports accuracy by how much of the located evidence was open,
how far each missed evidence chunk was from an opened one, and how often all evidence would be open if every
opened chunk also brought its neighbors. The control opens the same number of extra chunks at random, and its
coverage is computed exactly, not sampled.
"""
from collections import Counter
from math import comb
import sys

from common import document_sums, interval, paired

SYSTEMS = ('full', 'quick_flat')


def covered_by_random(pool: int, draws: int, required: int) -> float:
    """Chance that `draws` chunks picked from `pool` closed ones include all `required` missing evidence chunks."""
    return comb(draws, required) / comb(pool, required) if draws >= required else 0.0


def widened(opened: set[int], n_chunks: int, reach: int) -> set[int]:
    return {i for c in opened for i in range(c - reach, c + reach + 1) if 1 <= i <= n_chunks}


def main(argv=None):
    by = paired(sys.argv[1:] if argv is None else argv, SYSTEMS)
    located = {key: rows for key, rows in by.items() if rows['quick_flat']['gold_chunks']}
    print(f'{len(by)} questions, {len(located)} with located evidence')

    groups = {'all': [], 'some': [], 'none': []}
    distance = Counter()
    for rows in located.values():
        quick = rows['quick_flat']
        gold, opened = set(quick['gold_chunks']), set(quick['focused_chunks'])
        groups['all' if gold <= opened else 'some' if gold & opened else 'none'].append(rows)
        for chunk in gold - opened:
            distance[min((abs(chunk - c) for c in opened), default=None)] += 1
    mean_opened = sum(len(set(rows['quick_flat']['focused_chunks'])) for rows in located.values()) / len(located)
    print(f'quick map opened {mean_opened:.1f} chunks on average')
    for name, group in groups.items():
        print(f'  evidence open: {name:4s} {len(group):3d} questions ({len(group) / len(located):.3f})  '
              f'quick right {sum(r["quick_flat"]["right"] for r in group) / len(group):.3f}  '
              f'full attention right {sum(r["full"]["right"] for r in group) / len(group):.3f}')
    missed = sum(distance.values())
    near = {k: round(n / missed, 3) for k, n in sorted((k, n) for k, n in distance.items() if k is not None)[:4]}
    print(f'{missed} missed evidence chunks, share by distance to the nearest opened chunk: {near}')

    def widening(reach):
        def values(rows):
            quick = rows['quick_flat']
            gold, opened = set(quick['gold_chunks']), set(quick['focused_chunks'])
            wider = widened(opened, quick['n_chunks'], reach)
            random = covered_by_random(quick['n_chunks'] - len(opened), len(wider - opened), len(gold - opened))
            return float(gold <= wider), random, len(wider) / quick['n_chunks']
        return values

    for reach in (0, 1, 2):
        sums, counts, draws = document_sums(located, widening(reach))
        adjacent, random, share = sums.sum(axis=0) / counts.sum()
        low, high = interval((sums[:, 0] - sums[:, 1])[draws].sum(axis=1) / counts[draws].sum(axis=1))
        print(f'{reach} neighbors per side: all evidence open {adjacent:.4f}, same count at random {random:.4f}, '
              f'gap {adjacent - random:+.4f} [{low:+.4f}, {high:+.4f}], share of document open {share:.2f}')


if __name__ == '__main__':
    main()
