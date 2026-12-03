"""What the analysis scripts share: questions paired across systems, the retry rule and the time model."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_report import failed, load

# An answer that says the text lacks the fact. Fixed on 2026-11-28, before the documents it was first scored on were run.
GIVES_UP = re.compile(
    r"\b(not|n't|no|unable|cannot|can't)\b[^.\n]{0,80}\b(mention|provid|stat|specif|contain|found|find|determin|indicat|includ|information|available|answer)",
    re.I)
# time_model.py on the full-attention rows of LooGLE documents 14 to 39
SECONDS_PER_TOKEN, SECONDS_PER_READ = 0.1003, 2238.18e-9
N_BOOT = 2000


def paired(patterns: list[str], systems: tuple[str, ...]) -> dict[tuple, dict[str, dict]]:
    """Evaluation rows by (document, question), keeping the questions every one of `systems` answered."""
    by = defaultdict(dict)
    for row in load(patterns):
        if row['system'] in systems and row.get('phase', 'heldout') == 'heldout':
            by[row['doc_id'], row['question_id']][row['system']] = row
    complete = {key: rows for key, rows in sorted(by.items()) if set(rows) == set(systems)}
    if not complete:
        sys.exit(f'no question has rows for all of {systems} in {patterns}')
    return complete


def needs_retry(row: dict, gives_up: bool = True) -> bool:
    return failed(row) or bool(gives_up and GIVES_UP.search(row['answer'] or ''))


def modeled_seconds(tokens: float, reads: float) -> float:
    return SECONDS_PER_TOKEN * tokens + SECONDS_PER_READ * reads


def document_sums(by: dict[tuple, dict], values) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-document sums of `values(rows)`, per-document question counts, and bootstrap draws of whole documents."""
    by_doc = defaultdict(list)
    for (doc, _), rows in by.items():
        by_doc[doc].append(values(rows))
    sums = np.array([np.sum(qs, axis=0) for qs in by_doc.values()], dtype=float)
    counts = np.array([len(qs) for qs in by_doc.values()])
    draws = np.random.default_rng(0).integers(len(counts), size=(N_BOOT, len(counts)))
    return sums, counts, draws


def interval(samples) -> tuple[float, float]:
    low, high = np.quantile(samples, [.025, .975])
    return float(low), float(high)
