"""Measured answer time on questions whose three systems ran on the same GPUs.

    python scripts/analysis/matched_time.py --logs logs/ results/study17-*.jsonl results/study19-*.jsonl \
        results/study20-*.jsonl results/study21-*.jsonl

A result row does not record its hardware, so each row is matched to the Slurm log line of its answer by
document, question, system, stop reason, token count and seconds. The log's `nvidia-smi` header names the
GPUs. A question is kept when full attention, DA and the quick map each match exactly one GPU set and the
three sets are equal. Times exclude the shared document prefill. A quick answer that shows trouble or says
the text lacks the fact is charged for the full-attention answer as well.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from common import document_sums, interval, needs_retry, paired

SYSTEMS = ('full', 'da', 'quick_flat')
GPU = re.compile(r'\d+, (NVIDIA [^,]+), \d+ MiB\s*')
ANSWER = re.compile(r'([\w-]+) ([\w-]+) (full|da|quick_flat) heldout: (\w+) (\d+) tokens, ([\d.]+)s$')
FULL, DA, QUICK, CASCADE = range(4)


def gpus_by_answer(log_dir: Path) -> dict[tuple, set]:
    seen = defaultdict(set)
    for log in sorted(log_dir.glob('*.out')):
        lines = log.read_text(errors='replace').splitlines()
        cards = tuple(sorted(m[1].strip() for line in lines if (m := GPU.fullmatch(line))))
        if not cards:
            continue
        for line in lines:
            if m := ANSWER.search(line):
                doc, question, system, stop, tokens, seconds = m.groups()
                seen[doc, question, system, stop, int(tokens), float(seconds)].add(cards)
    return seen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--logs', type=Path, required=True, help='folder of Slurm .out files from the study jobs')
    p.add_argument('results', nargs='+')
    args = p.parse_args(argv)

    seen = gpus_by_answer(args.logs)
    groups, excluded = defaultdict(dict), Counter()
    for key, rows in paired(args.results, SYSTEMS).items():
        matches = [seen[r['doc_id'], r['question_id'], r['system'], r['stop_reason'], r['n_generated'], float(f"{r['wall_seconds']:.1f}")]
                   for r in rows.values()]
        if any(len(m) != 1 for m in matches):
            excluded['no single log line for a row'] += 1
        elif len(set.union(*matches)) != 1:
            excluded['systems ran on different GPUs'] += 1
        else:
            hardware, = matches[0]
            groups[hardware][key] = rows
    print('excluded questions:', dict(excluded))

    def times(rows):
        full, da, quick = (rows[s]['wall_seconds'] for s in SYSTEMS)
        return full, da, quick, quick + needs_retry(rows['quick_flat']) * full, float(needs_retry(rows['quick_flat']))

    for hardware, by in sorted(groups.items()):
        sums, counts, draws = document_sums(by, times)
        total, boot = sums.sum(axis=0), sums[draws].sum(axis=1)
        print(f'{", ".join(hardware)}: {len(by)} questions, {len(counts)} documents, {total[4]:.0f} second answers')
        for name, a, b in (('DA / full', DA, FULL), ('quick with retry / full', CASCADE, FULL), ('quick with retry / DA', CASCADE, DA)):
            low, high = interval(boot[:, a] / boot[:, b])
            print(f'  {name}: {total[a] / total[b]:.2f} [{low:.2f}, {high:.2f}]')


if __name__ == '__main__':
    main()
