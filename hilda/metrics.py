from __future__ import annotations

import re
import string
from collections import Counter

from hilda.types import Question, Trace

MODES = ('global', 'route', 'focus', 'local')
LONG_F1_CORRECT = 0.5
OPTION_F1_MATCH = 0.5
_CHOICE = re.compile(r'^\W*(?:(?:the\s+)?(?:answer|option|choice)\s*(?:is\s*)?:?\s*)?\(?(\d+(?:\s*(?:,|>|-|and|\s)\s*\d+)*)', re.I)
_ITEM = re.compile(r'^\s*(?:[-*]\s*)?(?:(\d+)\s*[.):]?\s*)?(.*?)\s*$')


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def exact_match(pred: str, golds: tuple[str, ...]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def _f1_one(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def f1(pred: str, golds: tuple[str, ...]) -> float:
    return max((_f1_one(pred, g) for g in golds), default=0.0)


def _listed_order(pred: str, options: tuple[str, ...]) -> list[str]:
    """Option numbers in the order a one-item-per-line answer names them.

    Models often renumber the items they reorder, so a line's option text decides its number;
    a line naming no option clearly, such as a lead-in sentence, is skipped.
    """
    order = []
    for line in pred.splitlines():
        number, text = _ITEM.match(line).groups()
        ranked = sorted(((_f1_one(text, opt), i) for i, opt in enumerate(options, 1)), reverse=True)
        if text and ranked[0][0] >= OPTION_F1_MATCH and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]):
            order.append(str(ranked[0][1]))
        elif number and not text:
            order.append(number)
    return order


def choice_match(pred: str, golds: tuple[str, ...], options: tuple[str, ...] = ()) -> float:
    """golds[0] is the option number(s), e.g. '3' or '2,1,3'; any further golds are option texts."""
    gold_nums = re.findall(r'\d+', golds[0])
    m = _CHOICE.match(pred)
    if m and gold_nums and re.findall(r'\d+', m.group(1)) == gold_nums:
        return 1.0
    if options and gold_nums and _listed_order(pred, options) == gold_nums:
        return 1.0
    return exact_match(pred, golds[1:]) if len(golds) > 1 else 0.0


def contains_match(pred: str, golds: tuple[str, ...]) -> float:
    """1.0 when a normalized gold answer appears as a run of whole words in the prediction.

    Protocol systems tend to answer in a sentence ("X is best known for Y"), which exact match
    would score as wrong.
    """
    words = normalize_answer(pred).split()
    for gold in golds:
        target = normalize_answer(gold).split()
        if target and any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1)):
            return 1.0
    return 0.0


def _is_correct(kind: str, pred: str, golds: tuple[str, ...], f1_value: float, em_value: float) -> bool:
    if kind == 'choice':
        return bool(em_value)
    if kind == 'short':
        return bool(contains_match(pred, golds))
    return f1_value >= LONG_F1_CORRECT


def first_focus_precision(tag_events: list[dict], gold_chunks) -> float | None:
    """Share of the chunks in the first focus that hold evidence; None without gold or a focus.

    A focus on every chunk scores low, so reading everything does not count as finding the evidence.
    """
    if not gold_chunks:
        return None
    first = next((set(e['ids']) for e in tag_events if e['tag'] == 'focus' and not e['closing'] and e['ids']), None)
    return None if first is None else len(first & set(gold_chunks)) / len(first)


def score(trace: Trace, question: Question, gold_chunks: frozenset[int]) -> dict:
    pred = trace.answer
    has_answer = pred is not None and pred.strip() != ''
    if has_answer and question.kind == 'choice':
        em = f1_value = choice_match(pred, question.answers, question.options)
    elif has_answer:
        em, f1_value = exact_match(pred, question.answers), f1(pred, question.answers)
    else:
        em = f1_value = 0.0
    correct = has_answer and _is_correct(question.kind, pred, question.answers, f1_value, em)

    protocol = trace.system != 'full'
    focused = set(trace.focused_chunks)
    hits = len(focused & gold_chunks)
    scored_evidence = protocol and bool(gold_chunks)
    attended = sum(trace.attended_by_mode.values())
    modes = list(MODES) + [m for m in trace.attended_by_mode if m not in MODES]

    out = dict(
        em=float(em),
        f1=float(f1_value),
        correct=bool(correct),
        has_answer=has_answer,
        evidence_recall=hits / len(gold_chunks) if scored_evidence else None,
        evidence_precision=(hits / len(focused) if focused else 0.0) if scored_evidence else None,
        invalid_refs=sum(len(e.invalid_ids) for e in trace.tag_events),
        used_global=bool(trace.used_global),
        followed_protocol=bool(focused) and has_answer if protocol else None,
        attended_decode=attended,
        attended_input=trace.input_attended,
        savings_vs_full=1 - attended / trace.full_attention_tokens if trace.full_attention_tokens > 0 else None,
        n_generated=trace.n_generated,
    )
    for m in modes:
        out[f'share_{m}'] = trace.attended_by_mode.get(m, 0) / attended if attended else 0.0
    return out
