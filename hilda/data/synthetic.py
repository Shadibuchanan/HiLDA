from __future__ import annotations

import itertools
import json
import random
import re
import zlib
from typing import Callable, Iterator, Sequence

from hilda.types import CharSpan, Document, Question

TOPICS: dict[str, dict] = {
    'energy': dict(unit='reactor', agent='engineer', product='fuel blend',
                   terms=('uranium enrichment', 'grid load balancing', 'coolant circulation', 'fusion confinement')),
    'shipping': dict(unit='freighter', agent='captain', product='trade route',
                     terms=('container logistics', 'harbor dredging', 'cargo manifests', 'tanker routing')),
    'medicine': dict(unit='clinic', agent='physician', product='compound',
                     terms=('vaccine trials', 'clinical dosage', 'cardiac surgery', 'antibiotic resistance')),
    'astronomy': dict(unit='telescope', agent='astronomer', product='nebula',
                      terms=('stellar spectroscopy', 'orbital mechanics', 'radio interferometry', 'dark matter surveys')),
    'finance': dict(unit='fund', agent='analyst', product='currency',
                    terms=('bond markets', 'currency hedging', 'credit auditing', 'pension portfolios')),
    'music': dict(unit='ensemble', agent='composer', product='symphony',
                  terms=('string quartets', 'choral harmony', 'jazz improvisation', 'orchestral scoring')),
}
TOPIC_NAMES = tuple(TOPICS)

MIN_HOP_GAP_TOKENS = 2500
FACT_TOKEN_RESERVE = 40

_ONSETS = ('b', 'd', 'k', 'l', 'm', 'n', 'r', 's', 't', 'v', 'z', 'th', 'qu', 'fr', 'gl')
_VOWELS = ('a', 'e', 'i', 'o', 'u', 'ae', 'ar', 'or')
_CODAS = ('', 'n', 'th', 'x', 's', 'r')


def _count_default(text: str) -> int:
    return len(text) // 4


def _name(rng: random.Random) -> str:
    syllables = ''.join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(rng.choice((2, 3))))
    return (syllables + rng.choice(_CODAS)).capitalize()


def _fresh_names(rng: random.Random, n: int, haystack: str) -> list[str]:
    names: list[str] = []
    while len(names) < n:
        cand = _name(rng)
        low = cand.lower()
        if len(cand) < 6 or low in haystack:
            continue
        if any(low in o.lower() or o.lower() in low for o in names):
            continue
        names.append(cand)
    return names


def _second_depth(rng: random.Random, first: float, gap: float, lo: float, hi: float) -> float:
    spans = [(a, b) for a, b in ((lo, first - gap), (first + gap, hi)) if b > a]
    if not spans:
        return lo if first > (lo + hi) / 2 else hi
    a, b = rng.choices(spans, weights=[s[1] - s[0] for s in spans])[0]
    return rng.uniform(a, b)


def _draw_depths(rng: random.Random, hops: Sequence[int], target_tokens: int) -> list[list[float]]:
    lo, hi = 0.03, 0.97
    gap = min(MIN_HOP_GAP_TOKENS / target_tokens, 0.45)
    out = []
    for h in hops:
        first = rng.uniform(lo, hi)
        out.append([first] if h == 1 else [first, _second_depth(rng, first, gap, lo, hi)])
    return out


def _facts(topic: str, hops: int, names: list[str], rng: random.Random) -> tuple[list[str], str, str]:
    t = TOPICS[topic]
    unit, agent, product = t['unit'], t['agent'], t['product']
    term_a, term_b = rng.sample(t['terms'], 2)
    ent, ans = names[0], names[-1]
    if hops == 1:
        fact = f'The {unit} {ent} is best known for its work on the {product} {ans}, a project tied to {term_a}.'
        question = f'Which {product} is the {unit} {ent} best known for working on?'
        return [fact], question, ans
    bridge = names[1]
    fact_a = f'The {unit} {ent} was led by the {agent} {bridge}, whose career centered on {term_a}.'
    fact_b = f'The {agent} {bridge} later became famous for the {product} {ans}, drawing on {term_b}.'
    question = f'Which {product} became famous through the {agent} who led the {unit} {ent}?'
    return [fact_a, fact_b], question, ans


def _reverse_question(topic: str, hops: int, names: list[str]) -> tuple[str, str]:
    t = TOPICS[topic]
    unit, agent, product = t['unit'], t['agent'], t['product']
    ent, ans = names[0], names[-1]
    if hops == 1:
        return f'Which {unit} is best known for its work on the {product} {ans}?', ent
    return f'Which {unit} was led by the {agent} who later became famous for the {product} {ans}?', ent


def make_document(
    seed: int,
    target_tokens: int,
    n_chains: int,
    filler: Sequence[str],
    count_tokens: Callable[[str], int] | None = None,
    *,
    depths: Sequence[Sequence[float]] | None = None,
    two_hop_fraction: float = 0.5,
    paired: bool = False,
) -> Document:
    """Each chain contributes one question with exact evidence spans, or two when `paired`:
    the second asks for the chain's first entity given its last, over the same evidence.

    `depths[i]` gives the requested position (fraction of the document) of each hop of
    chain i, in hop order, and fixes the hop count. Facts are inserted as their own
    paragraphs at the nearest unused paragraph boundary.
    """
    count = count_tokens or _count_default
    rng = random.Random(f'hilda-synthetic:{seed}:{target_tokens}:{n_chains}')
    if depths is not None:
        if len(depths) != n_chains:
            raise ValueError('depths needs one entry per chain')
        hops = [len(d) for d in depths]
        if any(h not in (1, 2) for h in hops):
            raise ValueError('chains have 1 or 2 hops')
        placed = [list(d) for d in depths]
    else:
        n2 = round(n_chains * two_hop_fraction)
        hops = [2] * n2 + [1] * (n_chains - n2)
        rng.shuffle(hops)
        placed = _draw_depths(rng, hops, target_tokens)

    paras = list(filler)
    start = rng.randrange(len(paras))
    budget = target_tokens - FACT_TOKEN_RESERVE * sum(hops)
    selected: list[str] = []
    used = 0
    for p in itertools.islice(itertools.cycle(paras[start:] + paras[:start]), 10**7):
        cost = count(p) + 1
        if used + cost > budget and selected:
            break
        selected.append(p)
        used += cost
    haystack = '\n'.join(selected).lower()

    offset = rng.randrange(len(TOPIC_NAMES))
    topics = [TOPIC_NAMES[(offset + i) % len(TOPIC_NAMES)] for i in range(n_chains)]
    chains, chain_names = [], []
    for topic, h in zip(topics, hops):
        names = _fresh_names(rng, h + 1, haystack)
        haystack += ' ' + ' '.join(n.lower() for n in names)
        chains.append(_facts(topic, h, names, rng))
        chain_names.append(names)

    boundaries = [0]
    for p in selected:
        boundaries.append(boundaries[-1] + len(p) + 2)
    total = boundaries[-1]
    taken: set[int] = set()
    slot_of: dict[tuple[int, int], int] = {}
    for ci, ds in enumerate(placed):
        for hi, d in enumerate(ds):
            order = sorted(range(len(boundaries)), key=lambda b: abs(boundaries[b] - d * total))
            slot = next(b for b in order if b not in taken)
            taken.add(slot)
            slot_of[(ci, hi)] = slot
    fact_at = {slot: (ci, hi) for (ci, hi), slot in slot_of.items()}

    pieces: list[str] = []
    spans: dict[tuple[int, int], CharSpan] = {}
    pos = 0
    for i in range(len(selected) + 1):
        if i in fact_at:
            ci, hi = fact_at[i]
            fact = chains[ci][0][hi]
            spans[(ci, hi)] = (pos, pos + len(fact))
            pieces.append(fact)
            pos += len(fact) + 2
        if i < len(selected):
            pieces.append(selected[i])
            pos += len(selected[i]) + 2
    text = '\n\n'.join(pieces)

    doc_id = f'syn-{target_tokens // 1000}k-{seed}'
    n_tokens = count(text)
    questions, depth_meta, topic_meta, gap_meta, chain_meta, direction_meta = [], {}, {}, {}, {}, {}
    for ci, (facts, qtext, ans) in enumerate(chains):
        ev = tuple(spans[(ci, hi)] for hi in range(hops[ci]))
        fracs = [round(s / len(text), 4) for s, _ in ev]
        asked = [(f'{doc_id}-q{ci}', qtext, ans, 'forward')]
        if paired:
            asked.append((f'{doc_id}-q{ci}r', *_reverse_question(topics[ci], hops[ci], chain_names[ci]), 'reverse'))
        for qid, question, answer, direction in asked:
            questions.append(Question(qid, question, (answer,), 'short', ev, topics[ci], hops[ci]))
            depth_meta[qid] = fracs
            topic_meta[qid] = topics[ci]
            gap_meta[qid] = round(abs(fracs[0] - fracs[1]) * n_tokens) if hops[ci] == 2 else None
            chain_meta[qid] = ci
            direction_meta[qid] = direction
    meta = dict(bucket=f'{round(target_tokens / 1000)}K', target_tokens=target_tokens, n_tokens=n_tokens,
                depths=depth_meta, topics=topic_meta, hop_gap_tokens=gap_meta)
    if paired:
        meta.update(chains=chain_meta, directions=direction_meta)
    return Document(doc_id, doc_id, text, tuple(questions), 'synthetic', meta)


def offline_filler(n: int, seed: int = 0) -> list[str]:
    """Deterministic placeholder prose for tests; real runs should use LooGLE filler."""
    rng = random.Random(f'offline-filler:{seed}')
    subjects = ('The old harbor town', 'A local historian', 'The regional council', 'Several farmers',
                'The village school', 'A travelling merchant', 'The river authority', 'Many residents')
    verbs = ('remembered', 'recorded', 'debated', 'repaired', 'surveyed', 'celebrated', 'questioned', 'described')
    objects = ('the changing seasons', 'an unusually long winter', 'the market schedule', 'a worn stone bridge',
               'the road to the coast', 'a disputed boundary', 'the annual harvest festival', 'a crumbling mill')
    tails = ('during the early decades of the century', 'after months of careful discussion',
             'without much agreement among the elders', 'before the first heavy rains arrived',
             'as visitors from the hills looked on', 'while the lamps were lit each evening')
    paragraphs = []
    for _ in range(n):
        sentences = [f'{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} {rng.choice(tails)}.'
                     for _ in range(rng.randint(4, 7))]
        paragraphs.append(' '.join(sentences))
    return paragraphs


def loogle_filler(path: str | None = None, paragraph_chars: int = 600) -> Iterator[str]:
    from hilda.data.loogle import resolve_path

    seen: set[str] = set()
    with open(resolve_path(path), encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['doc_id'] in seen:
                continue
            seen.add(row['doc_id'])
            sentences = re.split(r'(?<=[.!?])\s+', ' '.join(row['context'].split()))
            current = ''
            for s in sentences:
                current = f'{current} {s}'.strip()
                if len(current) >= paragraph_chars:
                    yield current
                    current = ''
            if current:
                yield current


def load_synthetic(
    lengths: list[int],
    docs_per_length: int,
    seed: int,
    split: str,
    count_tokens: Callable[[str], int] | None = None,
    n_chains: int = 8,
    filler_path: str | None = None,
    paired: bool = False,
) -> list[Document]:
    """LooGLE prose from `filler_path` (or HILDA_LOOGLE_PATH) as filler, otherwise offline filler."""
    import os

    path = filler_path or os.environ.get('HILDA_LOOGLE_PATH')
    base = seed * 1_000_003 + zlib.crc32(split.encode())
    pool = list(loogle_filler(path)) if path else []
    docs = []
    for length in lengths:
        for i in range(docs_per_length):
            doc_seed = base + i
            if path:
                filler = random.Random(doc_seed).sample(pool, len(pool))
            else:
                filler = offline_filler(max(50, length // 100), doc_seed)
            doc = make_document(doc_seed, length, n_chains, filler, count_tokens, paired=paired)
            doc.meta['filler'] = 'loogle' if path else 'offline'
            docs.append(doc)
    return docs
