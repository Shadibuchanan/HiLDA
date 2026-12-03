"""The quick and careful keyword maps, alone and with a full-attention second answer, against DA and full attention.

    python scripts/analysis/cascade.py "results/study17-*.jsonl,results/study20-*.jsonl" \
        "results/study19-*.jsonl,results/study21-*.jsonl"

Each argument is the comma-separated files of one document set. Every set is reported, then all of them pooled.
A second answer is taken on trouble (no answer, loop, token limit), or on trouble and on an answer that says
the text lacks the fact. It is the logged full-attention row of the same question, and both answers are charged.
The rule and the comparisons were fixed on 2026-11-28, before the quick map had been run on these documents.
"""
import collections
import math
import random
import sys

from common import GIVES_UP, N_BOOT, failed, load, modeled_seconds, needs_retry

NEED = ('full', 'da', 'static_flat', 'quick_flat')
# name: (first system, second system, whether giving up also triggers the second answer)
SYSTEMS = {'full': ('full', None, False), 'da': ('da', None, False), 'map': ('static_flat', None, False),
           'map > full (trouble)': ('static_flat', 'full', False),
           'map > full (trouble, gives up)': ('static_flat', 'full', True),
           'quick': ('quick_flat', None, False),
           'quick > full (trouble)': ('quick_flat', 'full', False),
           'quick > full (trouble, gives up)': ('quick_flat', 'full', True),
           'da > full (trouble)': ('da', 'full', False)}
PAIRS = (('quick > full (trouble, gives up)', 'da'), ('quick > full (trouble, gives up)', 'full'),
         ('quick > full (trouble, gives up)', 'map > full (trouble, gives up)'), ('quick', 'map'), ('quick', 'da'), ('quick', 'full'),
         ('quick > full (trouble)', 'da'), ('da', 'full'))
RIGHT, READS, TOKENS, WALL, SECOND = range(5)


def chain(v, first, second, gives_up):
    r = v[first]
    rows = [r, v[second]] if second and needs_retry(r, gives_up) else [r]
    return (rows[-1]['right'], sum(x['total_reads'] for x in rows), sum(x['n_generated'] for x in rows),
            sum(x['wall_seconds'] for x in rows), len(rows) - 1)


def sign_test(wins, losses):
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def report(title, by):
    keys = list(by)
    res = {n: {k: chain(by[k], *spec) for k in keys} for n, spec in SYSTEMS.items()}
    docs = sorted({d for d, _ in keys})
    by_doc = collections.defaultdict(list)
    for k in keys:
        by_doc[k[0]].append(k)
    rng = random.Random(0)
    boots = [[k for d in rng.choices(docs, k=len(docs)) for k in by_doc[d]] for _ in range(N_BOOT)]

    def tot(n, i, ks=keys):
        return sum(res[n][k][i] for k in ks)

    def priced(n, ks=keys):
        return modeled_seconds(tot(n, TOKENS, ks), tot(n, READS, ks)) / modeled_seconds(tot('full', TOKENS, ks), tot('full', READS, ks))

    def interval(f):
        xs = sorted(f(b) for b in boots)
        return xs[N_BOOT // 40], xs[N_BOOT - N_BOOT // 40 - 1]

    kinds = dict(collections.Counter(v['full'].get('question_kind') for v in by.values()))
    print(f'\n== {title}: {len(keys)} questions, {len(docs)} documents, kinds {kinds}')
    print(f'{"system":33s} right  acc    reads  tokens  wall   modeled  second answers')
    for n in SYSTEMS:
        print(f'{n:33s} {tot(n, RIGHT):4.0f}  {tot(n, RIGHT) / len(keys):.3f}  x{tot(n, READS) / tot("full", READS):.2f}  '
              f'x{tot(n, TOKENS) / tot("full", TOKENS):.2f}   x{tot(n, WALL) / tot("full", WALL):.2f}  x{priced(n):.2f}    {tot(n, SECOND)}')
    for a, b in PAIRS:
        won = sum(res[a][k][RIGHT] > res[b][k][RIGHT] for k in keys)
        lost = sum(res[a][k][RIGHT] < res[b][k][RIGHT] for k in keys)
        lo, hi = interval(lambda ks: sum(res[a][k][RIGHT] - res[b][k][RIGHT] for k in ks) / len(ks))
        rl, rh = interval(lambda ks: tot(a, READS, ks) / tot(b, READS, ks))
        ml, mh = interval(lambda ks: priced(a, ks) / priced(b, ks))
        print(f'{a} vs {b}: {(tot(a, RIGHT) - tot(b, RIGHT)) / len(keys):+.3f} [{lo:+.3f}, {hi:+.3f}] +{won} -{lost} p={sign_test(won, lost):.3f}'
              f' | reads {tot(a, READS) / tot(b, READS):.2f} [{rl:.2f}, {rh:.2f}] tokens {tot(a, TOKENS) / tot(b, TOKENS):.2f}'
              f' modeled time {priced(a) / priced(b):.2f} [{ml:.2f}, {mh:.2f}]')
    for s in NEED:
        calm = [v for v in by.values() if not failed(v[s])]
        up = [v for v in calm if GIVES_UP.search(v[s]['answer'])]
        print(f'{s:12s} trouble {len(by) - len(calm)}; calm {len(calm)} right {sum(v[s]["right"] for v in calm):.0f}; '
              f'gives up {len(up)}, right among those {sum(v[s]["right"] for v in up):.0f}, full attention right on those {sum(v["full"]["right"] for v in up):.0f}; '
              f'stop {dict(collections.Counter(v[s]["stop_reason"] for v in by.values()))}')


def main(argv=None):
    patterns = sys.argv[1:] if argv is None else argv
    pooled = {}
    for pattern in patterns:
        by = collections.defaultdict(dict)
        for r in load(pattern.split(',')):
            by[(r['doc_id'], r['question_id'])][r['system']] = r
        dropped = sum(not all(s in v for s in NEED) for v in by.values())
        by = {k: v for k, v in by.items() if all(s in v for s in NEED)}
        unjudged = sum(v[s].get('question_kind') == 'long' and not v[s].get('judged') for v in by.values() for s in NEED)
        print(f'\n{pattern}: complete questions {len(by)}, incomplete {dropped}, free-text rows without a judge grade {unjudged}')
        report(pattern, by)
        pooled.update(by)
    if len(patterns) > 1:
        report('pooled', pooled)


if __name__ == '__main__':
    main()
