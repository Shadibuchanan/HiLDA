from __future__ import annotations

import ast
import json
import os
import re
from bisect import bisect_right
from collections import Counter, defaultdict

from hilda.data.splits import is_dev
from hilda.types import CharSpan, Document, Question

LENGTH_BUCKETS = (('16K', 24_576), ('32K', 49_152), ('64K', float('inf')))
MATCH_THRESHOLD = 0.6
DEV_FRACTION = 0.05
SPLIT_SEED = 0
_OPTION = re.compile(r'^\s*(\d+)\s*[.)]\s*(\S.*?)\s*$')


def resolve_path(path: str | None = None) -> str:
    path = path or os.environ.get('HILDA_LOOGLE_PATH')
    if path:
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download('bigai-nlco/LooGLE', 'data/longdep_qa.jsonl', repo_type='dataset')


def length_bucket(n_tokens: int) -> str:
    return next(name for name, limit in LENGTH_BUCKETS if n_tokens <= limit)


def parse_options(question: str) -> list[str]:
    """Option texts when the question lists consecutively numbered options starting at 1, else []."""
    options: list[str] = []
    for line in question.splitlines():
        m = _OPTION.match(line)
        if m and int(m.group(1)) == len(options) + 1:
            options.append(m.group(2))
    return options if len(options) >= 2 else []


def _answers(answer: str, options: list[str]) -> tuple[str, tuple[str, ...]]:
    """Choice only when the gold answer is option numbers; a textual answer to a listed-options question stays 'long'."""
    if options and re.fullmatch(r'[\d,.\s]+', answer):
        nums = re.findall(r'\d+', answer)
        if len(nums) == 1 and 1 <= int(nums[0]) <= len(options):
            return 'choice', (nums[0], options[int(nums[0]) - 1])
        return 'choice', (','.join(nums),)
    return 'long', (answer,)


class _Normalized:
    """Whitespace-collapsed view of a text with a map back to original offsets."""

    def __init__(self, text: str):
        toks = list(re.finditer(r'\S+', text))
        self.text = ' '.join(m.group() for m in toks)
        self._orig = [(m.start(), m.end()) for m in toks]
        self._norm_start = []
        pos = 0
        for m in toks:
            self._norm_start.append(pos)
            pos += m.end() - m.start() + 1

    def to_original(self, a: int, b: int) -> CharSpan:
        i = bisect_right(self._norm_start, a) - 1
        j = bisect_right(self._norm_start, b - 1) - 1
        start = min(self._orig[i][0] + a - self._norm_start[i], self._orig[i][1])
        end = min(self._orig[j][0] + b - self._norm_start[j], self._orig[j][1])
        return start, end


def _words(s: str) -> list[str]:
    return re.findall(r'\w+', s.lower())


class _FuzzyIndex:
    """Sentence windows of a context, scored against an evidence string by token overlap."""

    MAX_WINDOW = 3
    COMMON_DF = 40

    def __init__(self, text: str):
        ends = [m.end() for m in re.finditer(r'[.!?]["\')\]]?(?=\s)', text)] + [len(text)]
        self.spans: list[CharSpan] = []
        start = 0
        for end in ends:
            seg = text[start:end]
            lead = len(seg) - len(seg.lstrip())
            if seg.strip():
                self.spans.append((start + lead, end))
            start = end
        self.counts = [Counter(_words(text[a:b])) for a, b in self.spans]
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self.counts):
            for w in c:
                self.postings[w].append(i)

    def best(self, evidence: str) -> tuple[float, CharSpan | None]:
        ev = Counter(_words(evidence))
        n_ev = sum(ev.values())
        if not n_ev:
            return 0.0, None
        hits: Counter = Counter()
        for w in ev:
            posting = self.postings.get(w, ())
            if len(posting) <= self.COMMON_DF:
                hits.update(posting)
        best_score, best_span, best_len = 0.0, None, 0
        for anchor, _ in hits.most_common(12):
            for k in range(1, self.MAX_WINDOW + 1):
                for first in range(max(0, anchor - k + 1), min(anchor, len(self.spans) - k) + 1):
                    window: Counter = Counter()
                    for c in self.counts[first:first + k]:
                        window.update(c)
                    n_win = sum(window.values())
                    overlap = sum((ev & window).values())
                    if not overlap:
                        continue
                    p, r = overlap / n_win, overlap / n_ev
                    score = 5 * p * r / (4 * p + r)
                    if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and n_win < best_len):
                        best_score, best_len = score, n_win
                        best_span = (self.spans[first][0], self.spans[first + k - 1][1])
        return best_score, best_span


def locate_evidence(context: str, evidence: list[str], threshold: float = MATCH_THRESHOLD):
    """Returns (spans, exact_count, missed) where spans are original-text offsets of located evidence."""
    norm = _Normalized(context)
    fuzzy: _FuzzyIndex | None = None
    spans: list[CharSpan] = []
    exact = 0
    missed: list[str] = []
    for ev in evidence:
        target = ' '.join(ev.split())
        at = norm.text.find(target) if target else -1
        if at >= 0:
            spans.append(norm.to_original(at, at + len(target)))
            exact += 1
            continue
        fuzzy = fuzzy or _FuzzyIndex(context)
        score, span = fuzzy.best(ev)
        if span is not None and score >= threshold:
            spans.append(span)
        else:
            missed.append(ev)
    return spans, exact, missed


def _parse_evidence(raw) -> list[str]:
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raw = [raw]
    return [e for e in raw if isinstance(e, str) and e.strip()]


def _build_document(doc_id: str, rows: list[dict], threshold: float) -> Document:
    context = rows[0]['context']
    questions = []
    stats = dict(total=0, exact=0, fuzzy=0, missed=0)
    missed_items: list[tuple[str, str]] = []
    for row in rows:
        options = parse_options(row['question'])
        spans, exact, missed = locate_evidence(context, _parse_evidence(row['evidence']), threshold)
        stats['total'] += len(spans) + len(missed)
        stats['exact'] += exact
        stats['fuzzy'] += len(spans) - exact
        stats['missed'] += len(missed)
        missed_items += [(row['id'], m) for m in missed]
        kind, answers = _answers(str(row['answer']).strip(), options)
        questions.append(Question(row['id'], row['question'], answers, kind, tuple(dict.fromkeys(spans)),
                                  options=tuple(options)))
    n_tokens = len(context) // 4
    located = stats['exact'] + stats['fuzzy']
    meta = dict(bucket=length_bucket(n_tokens), n_tokens=n_tokens, evidence_stats=stats,
                evidence_rate=located / stats['total'] if stats['total'] else None, missed_evidence=missed_items)
    return Document(doc_id, rows[0].get('title', doc_id), context, tuple(questions), 'loogle', meta)


def load_loogle(path: str | None = None, max_docs: int | None = None, split: str = 'all',
                threshold: float = MATCH_THRESHOLD) -> list[Document]:
    """split is 'dev', 'eval' or 'all'; dev/eval use a stable hash of the doc id (see splits.py)."""
    by_doc: dict[str, list[dict]] = {}
    with open(resolve_path(path), encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            by_doc.setdefault(row['doc_id'], []).append(row)
    if split not in ('dev', 'eval', 'all'):
        raise ValueError(f'unknown split {split!r}')
    ids = [i for i in by_doc if split == 'all' or is_dev(i, DEV_FRACTION, SPLIT_SEED) == (split == 'dev')]
    return [_build_document(i, by_doc[i], threshold) for i in ids[:max_docs]]


def localization_report(docs: list[Document]) -> dict:
    """Evidence localization rate overall and per length bucket."""
    def rate(group: list[Document]) -> dict:
        total = sum(d.meta['evidence_stats']['total'] for d in group)
        exact = sum(d.meta['evidence_stats']['exact'] for d in group)
        fuzzy = sum(d.meta['evidence_stats']['fuzzy'] for d in group)
        return dict(docs=len(group), evidence=total, exact=exact, fuzzy=fuzzy,
                    rate=(exact + fuzzy) / total if total else None)

    out = {'all': rate(docs)}
    for bucket in sorted({d.meta['bucket'] for d in docs}):
        out[bucket] = rate([d for d in docs if d.meta['bucket'] == bucket])
    return out
