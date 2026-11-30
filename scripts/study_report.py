"""Tables for the held-out study, as markdown on stdout.

    python scripts/study_report.py results/study-g31-*.jsonl [--open DEV.jsonl --hidden DEV-hidden.jsonl]

Accuracy uses the rubric judge's grade for free-text questions when a `.judge.jsonl` file sits
beside the results, and the stored score otherwise. Intervals resample whole documents.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hilda.metrics import first_focus_precision

N_BOOT = 2000
ORDER = ('full', 'da', 'static_flat', 'refined_flat', 'static_flat+nominate', 'refined_flat+nominate',
         'static_hier', 'refined_hier',
         'static_flat@hidden', 'refined_flat@hidden', 'static_hier@hidden', 'refined_hier@hidden')


def load(patterns: list[str]) -> list[dict]:
    """Rows keyed by (document, question, system, phase); a rerun's later row replaces the earlier."""
    rows = {}
    for path in sorted({f for p in patterns for f in glob.glob(p) if f.endswith('.jsonl')
                        and not f.endswith(('.judge.jsonl', '.maps.jsonl'))}):
        grades = {}
        judged = Path(path).with_suffix('.judge.jsonl')
        if judged.exists():
            for line in judged.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    record = json.loads(line)
                    grades[tuple(record['key'])] = record['grade']
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['doc_id'], row['question_id'], row['system'], row.get('phase'))
            row['grade'] = grades.get(key)
            row['judged'] = row['grade'] is not None
            row['right'] = float(row['grade'] == 'correct') if row['judged'] else float(row['correct'])
            row['ffp'] = first_focus_precision(row['tag_events'], row['gold_chunks'])
            row['input_reads'] = row.get('attended_input') or _open_input_reads(row)
            row['total_reads'] = row['attended_decode'] + row['input_reads'] + row.get('nominate_reads', 0)
            rows[key] = row
    return list(rows.values())


def _open_input_reads(row: dict) -> int:
    n = row['suffix_tokens']
    return n * row['prefix_tokens'] + n * (n + 1) // 2


def by_doc(rows: list[dict], value) -> dict[str, list[float]]:
    out = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None:
            out[r['doc_id']].append(float(v))
    return out


def mean_ci(per_doc: dict[str, list[float]], rng) -> tuple[float, float, float] | None:
    if not per_doc:
        return None
    sums = np.array([sum(v) for v in per_doc.values()])
    counts = np.array([len(v) for v in per_doc.values()])
    idx = rng.integers(0, len(sums), size=(N_BOOT, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return sums.sum() / counts.sum(), *np.percentile(boot, [2.5, 97.5])


def ratio_ci(rows: list[dict], base: dict[tuple, dict], key: str, rng) -> tuple[float, float, float] | None:
    num, den = defaultdict(float), defaultdict(float)
    for r in rows:
        b = base.get((r['doc_id'], r['question_id']))
        if b is not None:
            num[r['doc_id']] += r[key]
            den[r['doc_id']] += b[key]
    if not num:
        return None
    docs = sorted(num)
    n, d = np.array([num[k] for k in docs]), np.array([den[k] for k in docs])
    idx = rng.integers(0, len(docs), size=(N_BOOT, len(docs)))
    boot = n[idx].sum(axis=1) / d[idx].sum(axis=1)
    return n.sum() / d.sum(), *np.percentile(boot, [2.5, 97.5])


def paired_difference(a: list[dict], b: list[dict], value, rng) -> tuple[float, float, float, int] | None:
    """Mean of value(a) - value(b) over questions both answered, resampling documents."""
    other = {(r['doc_id'], r['question_id']): r for r in b}
    diffs = defaultdict(list)
    for r in a:
        o = other.get((r['doc_id'], r['question_id']))
        if o is not None and value(r) is not None and value(o) is not None:
            diffs[r['doc_id']].append(value(r) - value(o))
    stats = mean_ci(diffs, rng)
    return None if stats is None else (*stats, sum(len(v) for v in diffs.values()))


def fmt(stats, digits=2) -> str:
    if stats is None:
        return 'n/a'
    return f'{stats[0]:.{digits}f} [{stats[1]:.{digits}f}, {stats[2]:.{digits}f}]'


def systems_in(rows: list[dict]) -> list[str]:
    present = {r['system'] for r in rows}
    preferred = [system for system in ORDER if system in present]
    return preferred + sorted(present.difference(preferred))


def heldout_table(rows: list[dict], rng) -> list[str]:
    held = [r for r in rows if r.get('phase', 'heldout') == 'heldout']
    full = {(r['doc_id'], r['question_id']): r for r in held if r['system'] == 'full'}
    lines = ['| System | Questions | Docs | Accuracy | First focus on evidence | Fell back | Cut off | Decode reads vs full | Total reads vs full |',
             '|---|---|---|---|---|---|---|---|---|']
    for system in systems_in(held):
        g = [r for r in held if r['system'] == system]
        cut = mean_ci(by_doc(g, lambda r: r['stop_reason'] in ('loop', 'max_tokens')), rng)
        lines.append(' | '.join([
            f'| {system}', str(len(g)), str(len({r["doc_id"] for r in g})),
            fmt(mean_ci(by_doc(g, lambda r: r['right']), rng)),
            fmt(mean_ci(by_doc(g, lambda r: r['ffp']), rng)) if system not in ('full',) else 'n/a',
            f'{mean_ci(by_doc(g, lambda r: r["used_global"]), rng)[0]:.2f}' if system not in ('full', 'da') else 'n/a',
            f'{cut[0]:.2f}',
            fmt(ratio_ci(g, full, 'attended_decode', rng)),
            fmt(ratio_ci(g, full, 'total_reads', rng)) + ' |',
        ]))
    return lines


def failed(row: dict) -> bool:
    """True when an attempt's failure shows without a gold answer: it gave no answer, or the loop
    check or the token limit stopped it."""
    return not (row.get('answer') or '').strip() or row['stop_reason'] in ('loop', 'max_tokens')


def retried(rows: list[dict]) -> list[dict]:
    """Held-out rows of every system but full attention, as they would be if each failed attempt
    were answered again with full attention. The new rows are named like `refined_flat+full`.

    The retry is the logged full-attention row for the same question. Decoding is greedy and every
    question starts from the same cached document, so running it again would repeat that row. Its
    reads are added to those of the failed attempt.
    """
    held = [r for r in rows if r.get('phase', 'heldout') == 'heldout']
    full = {(r['doc_id'], r['question_id']): r for r in held if r['system'] == 'full'}
    out = []
    for r in held:
        again = full.get((r['doc_id'], r['question_id']))
        if r['system'] == 'full' or again is None:
            continue
        retry = failed(r)
        out.append({**r, 'system': r['system'] + '+full', 'retried': retry,
                    'right': again['right'] if retry else r['right'],
                    'total_reads': r['total_reads'] + (again['total_reads'] if retry else 0)})
    return out


def retry_table(rows: list[dict], rng) -> list[str]:
    held = [r for r in rows if r.get('phase', 'heldout') == 'heldout']
    full = {(r['doc_id'], r['question_id']): r for r in held if r['system'] == 'full'}
    again = retried(rows)
    lines = ['| System | Questions | Accuracy alone | Total reads vs full alone | Retried | Accuracy with retry | Total reads vs full with retry |',
             '|---|---|---|---|---|---|---|']
    for system in systems_in(held):
        alone = [r for r in held if r['system'] == system and (r['doc_id'], r['question_id']) in full]
        both = [r for r in again if r['system'] == system + '+full']
        cells = [f'| {system}', str(len(alone)), fmt(mean_ci(by_doc(alone, lambda r: r['right']), rng)),
                 fmt(ratio_ci(alone, full, 'total_reads', rng))]
        if both:
            cells += [str(sum(r['retried'] for r in both)), fmt(mean_ci(by_doc(both, lambda r: r['right']), rng)),
                      fmt(ratio_ci(both, full, 'total_reads', rng))]
        else:
            cells += ['n/a'] * 3
        lines.append(' | '.join(cells) + ' |')
    return lines


def refinement_effect(rows: list[dict], rng) -> list[str]:
    held = [r for r in rows if r.get('phase', 'heldout') == 'heldout']
    groups = sorted({r.get('group') or 'all' for r in held})
    lines = ['| Layout | Held-out group | Questions | Static accuracy | Refined accuracy | Refined minus static | First-focus change |',
             '|---|---|---|---|---|---|---|']
    for layout in ('flat', 'hier', 'flat@hidden', 'hier@hidden'):
        static = [r for r in held if r['system'] == f'static_{layout}']
        refined = [r for r in held if r['system'] == f'refined_{layout}']
        if not static or not refined:
            continue
        for group in ['all', *[g for g in groups if g != 'all']] if len(groups) > 1 else ['all']:
            pick = (lambda r: True) if group == 'all' else (lambda r, g=group: (r.get('group') or 'all') == g)
            s, f = [r for r in static if pick(r)], [r for r in refined if pick(r)]
            diff = paired_difference(f, s, lambda r: r['right'], rng)
            ffp = paired_difference(f, s, lambda r: r['ffp'], rng)
            lines.append(f'| {layout} | {group} | {len(s)} | {fmt(mean_ci(by_doc(s, lambda r: r["right"]), rng))} | '
                         f'{fmt(mean_ci(by_doc(f, lambda r: r["right"]), rng))} | {fmt(diff)} | {fmt(ffp)} |')
    return lines


def cost_recovery(rows: list[dict]) -> list[str]:
    """Reads per question in millions and the question count at which each map system has paid
    back its refinement and adaptation against DA and against full attention."""
    held = [r for r in rows if r.get('phase', 'heldout') == 'heldout']
    per_q = {s: np.mean([r['total_reads'] for r in held if r['system'] == s]) for s in systems_in(held)}
    lines = ['| System | Reads per held-out question (M) | Adaptation questions per doc | Reads per adaptation question (M) | Review and map-edit reads per doc (M) | Breaks even with DA after | Breaks even with full after |',
             '|---|---|---|---|---|---|---|']
    for system in systems_in(held):
        # a map frozen and reused under another input view was adapted under the main one
        adapt = [r for r in rows if r['system'] == system.partition('@')[0] and r.get('phase') == 'adapt']
        docs = {r['doc_id'] for r in adapt}
        n_adapt = len(adapt) / len(docs) if docs else 0.0
        c_adapt = np.mean([r['total_reads'] for r in adapt]) if adapt else 0.0
        # scout reads count at full weight, which is exact when the reader reviews its own attempts
        refine = np.mean([next(r['refine_reads_total'] + r.get('scout_reads_total', 0) for r in adapt if r['doc_id'] == d)
                          for d in docs]) if docs else 0.0
        upfront = n_adapt * (c_adapt - per_q[system]) + refine

        def breakeven(base: str) -> str:
            if base not in per_q or system == base:
                return 'n/a'
            saving = per_q[base] - per_q[system]
            if saving <= 0:
                return 'never'
            return f'{max(upfront, 0) / saving:.1f} questions' if upfront > 0 else 'first question'

        lines.append(f'| {system} | {per_q[system] / 1e6:.2f} | {n_adapt:.1f} | {c_adapt / 1e6:.2f} | {refine / 1e6:.2f} | '
                     f'{breakeven("da")} | {breakeven("full")} |')
    return lines


def refinement_log(patterns: list[str]) -> list[str]:
    steps = answered = with_quotes = with_edits = operations = docs = note_items = 0
    for path in sorted({f for p in patterns for f in glob.glob(p)}):
        maps = Path(path).with_suffix('.maps.jsonl')
        if not maps.exists():
            continue
        for line in maps.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            docs += 1
            note_items += sum(1 for item in record.get('notes', '').splitlines() if item.startswith('- '))
            for update in record['updates']:
                steps += 1
                answered += bool(update.get('answered'))
                with_quotes += bool(update.get('quotes'))
                with_edits += bool(update.get('operations'))
                operations += update.get('operations', 0)
    if not steps:
        return ['No refinement log found.']
    return [f'{steps} refinement steps over {docs} document-system pairs. The reader answered in {answered}, copied at '
            f'least one locatable sentence in {with_quotes}, and the map changed in {with_edits} ({operations} '
            f'operations). Final maps hold {note_items / docs:.1f} notes on average.']


def input_view(open_rows: list[dict], hidden_rows: list[dict], rng) -> list[str]:
    lines = ['| System | Input read | Questions | Accuracy | First focus on evidence | Fell back | Total reads per question (M) |',
             '|---|---|---|---|---|---|---|']
    keys = {(r['doc_id'], r['question_id'], r['system']) for r in hidden_rows}
    for system in ('static_flat', 'static_hier'):
        for label, rows in (('open', open_rows), ('hidden', hidden_rows)):
            g = [r for r in rows if r['system'] == system and (r['doc_id'], r['question_id'], r['system']) in keys]
            if not g:
                continue
            lines.append(f'| {system} | {label} | {len(g)} | {fmt(mean_ci(by_doc(g, lambda r: r["right"]), rng))} | '
                         f'{fmt(mean_ci(by_doc(g, lambda r: r["ffp"]), rng))} | '
                         f'{np.mean([r["used_global"] for r in g]):.2f} | {np.mean([r["total_reads"] for r in g]) / 1e6:.2f} |')
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('results', nargs='+')
    p.add_argument('--open', nargs='*', default=[], help='development results with the input read open')
    p.add_argument('--hidden', nargs='*', default=[], help='the same questions with the input read hidden')
    args = p.parse_args(argv)
    rng = np.random.default_rng(0)

    rows = load(args.results)
    for source in sorted({r['source'] for r in rows}):
        part = [r for r in rows if r['source'] == source]
        judged = sum(r['judged'] for r in part)
        print(f'\n## {source}: {len(part)} rows, {judged} graded by the judge\n')
        print('\n'.join(heldout_table(part, rng)))
        print('\n### Refinement effect on held-out questions\n')
        print('\n'.join(refinement_effect(part, rng)))
        print('\n### Retrying failed attempts with full attention\n')
        print('\n'.join(retry_table(part, rng)))
        print('\n### Cost per question and break-even\n')
        print('\n'.join(cost_recovery(part)))
    print('\n### Refinement steps\n')
    print('\n'.join(refinement_log(args.results)))
    if args.open and args.hidden:
        print('\n## Input read open versus hidden on the development set\n')
        print('\n'.join(input_view(load(args.open), load(args.hidden), rng)))


if __name__ == '__main__':
    main()
