from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hilda.chunking import chunk_document, evidence_chunk_ids
from hilda.engine import Engine
from hilda.maps import ExtractiveDescriber, LLMDescriber, build_map
from hilda.prompt import PROMPT_VERSION
from hilda.types import SYSTEMS, Protocol


NON_LANGUAGE_WEIGHTS = ('vision', 'audio', 'lm_head')


def load_model(model_id: str, dtype: str = 'bfloat16', device: str = 'auto'):
    # Gemma 4 checkpoints are multimodal wrappers; AutoModelForCausalLM maps them in
    # current transformers, and the image-text class is the fallback for ones it does not
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if device == 'auto' and torch.cuda.device_count() > 1:
        # a model split over several GPUs needs room on each for its share of the KV cache
        device = 'balanced'
    kwargs = dict(dtype=getattr(torch, dtype), device_map=device, output_loading_info=True)
    try:
        model, info = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        model, info = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    # a renamed checkpoint key loads as a random weight with only a warning; Gemma 4 12B
    # already renames its vision embedder, so only text-path gaps are fatal
    lost = sorted(k for k in info['missing_keys'] if not any(part in k for part in NON_LANGUAGE_WEIGHTS))
    if lost:
        raise RuntimeError(f'{model_id} left {len(lost)} language-model weights uninitialized, e.g. {lost[:3]}')
    return model.eval(), tokenizer


def attention_layout(model) -> dict:
    config = model.config.get_text_config()
    layer_types = getattr(config, 'layer_types', None) or ['full_attention'] * config.num_hidden_layers
    sliding = 'sliding_attention' in layer_types
    return {
        'n_layers': len(layer_types),
        'full_attention_layers': layer_types.count('full_attention'),
        'sliding_window': config.sliding_window if sliding else None,
    }


def _synthetic(args, count_tokens):
    from hilda.data import load_synthetic
    from hilda.data.loogle import resolve_path
    lengths = [int(n) for n in args.lengths.split(',')]
    filler_path = resolve_path(args.loogle_path) if args.filler == 'loogle' else None
    return load_synthetic(lengths, args.docs, args.seed, args.split, count_tokens, filler_path=filler_path,
                          paired=getattr(args, 'paired', False))


def _loogle(args, count_tokens):
    from hilda.data import load_loogle
    return load_loogle(args.loogle_path, args.docs, args.split)


DATASETS = {'synthetic': _synthetic, 'loogle': _loogle}

DESCRIBERS = {
    'extractive': lambda model, tokenizer: ExtractiveDescriber(),
    'llm': LLMDescriber,
}


def completed(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        # a killed job can leave one half-written line; drop it so it is rerun
        data = data[:data.rfind(b'\n') + 1]
        path.write_bytes(data)
    rows = (json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip())
    return {(r['doc_id'], r['question_id'], r['system']) for r in rows}


def scored_row(trace, question, chunks, meta: dict) -> dict:
    from hilda.metrics import score

    gold = evidence_chunk_ids(question, chunks)
    return {**asdict(trace), **score(trace, question, gold), **meta, 'gold_chunks': sorted(gold),
            'gold_answers': list(question.answers), 'question_kind': question.kind,
            'question_text': question.text}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Run HiLDA baselines and static map systems.')
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', choices=DATASETS, default='synthetic')
    p.add_argument('--systems', default='full,da,static_flat,static_hier')
    p.add_argument('--lengths', default='16000,32000,64000')
    p.add_argument('--docs', type=int, default=1, help='documents per length (synthetic) or in total (loogle)')
    p.add_argument('--split', choices=('dev', 'eval'), default='dev')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--loogle-path', default=None)
    p.add_argument('--filler', choices=('loogle', 'offline'), default='loogle',
                   help='synthetic haystack prose; offline is repetitive placeholder text for smoke tests')
    p.add_argument('--describer', choices=DESCRIBERS, default='extractive')
    p.add_argument('--max-new-tokens', type=int, default=1024)
    p.add_argument('--input-chunk-tokens', type=int, default=4096,
                   help='tokens per forward pass when reading the document and each question')
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device', default='auto')
    p.add_argument('--input-view', choices=('open', 'hidden'), default='open',
                   help='hidden: map systems read their instructions, map and question without seeing the chunks')
    p.add_argument('--out', default='results/run.jsonl')
    args = p.parse_args(argv)
    static = {name for name, spec in SYSTEMS.items() if not spec.refined}
    unknown = set(args.systems.split(',')) - static
    if unknown:
        p.error(f'unknown systems {sorted(unknown)}; choose from {sorted(static)} (refined systems run in hilda.study)')
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = completed(out)

    model, tokenizer = load_model(args.model, args.dtype, args.device)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def count_tokens(text):
        return len(encode(text))

    systems = [SYSTEMS[name] for name in args.systems.split(',')]
    engine = Engine(model, tokenizer, max_new_tokens=args.max_new_tokens,
                    input_chunk_tokens=args.input_chunk_tokens)
    describer = DESCRIBERS[args.describer](model, tokenizer)
    run_meta = {'model': args.model, 'describer': args.describer, 'prompt_version': PROMPT_VERSION,
                'seed': args.seed, 'split': args.split, 'input_view': args.input_view,
                **attention_layout(model)}

    with out.open('a', encoding='utf-8') as sink:
        for doc in DATASETS[args.dataset](args, count_tokens):
            pending = [(q, s) for q in doc.questions for s in systems if (doc.id, q.id, s.name) not in done]
            if not pending:
                continue
            chunks = chunk_document(doc, encode)
            needs_map = any(s.protocol is Protocol.MAP for s in systems)
            cmap = build_map(chunks, describer, count_tokens) if needs_map else None
            session = engine.open_document(doc, chunks)
            doc_meta = {
                **run_meta,
                'source': doc.source,
                'length_bucket': doc.meta.get('bucket'),
                'n_chunks': len(chunks),
                'map_construction_tokens': cmap.construction_tokens if cmap else None,
            }
            for question, system in pending:
                trace = session.answer(question, system, cmap, args.input_view == 'hidden')
                row = scored_row(trace, question, chunks, doc_meta)
                sink.write(json.dumps(row) + '\n')
                sink.flush()
                print(f'{doc.id} {question.id} {system.name}: {trace.stop_reason} '
                      f'{trace.n_generated} tokens, {trace.wall_seconds:.1f}s', flush=True)


if __name__ == '__main__':
    main()
