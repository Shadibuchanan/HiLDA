"""Held-out study: static and refined maps against full attention and DA on evaluation documents.

Each document's questions split into adaptation and held-out sets. A refined system answers
the adaptation questions in order, and PEEK's policy updates its map from the trajectories it
reviews, then it answers the held-out questions with the map frozen. Every other system answers
only the held-out questions. Maps start from the same extractive entries and reset per document.

`--scout` picks who reviews a trajectory: `none` (the reader, from the trajectory alone), `self`
(the reader, with the whole document visible), or a model id (a second, usually cheaper model
with the whole document visible from its own cache). `--review trouble` reviews only attempts
that visibly struggled, and `always` reviews every adaptation question. `--text-step trouble`
runs PEEK's Distiller and Cartographer only on the reviewed attempts that struggled, so the
others cost the scout's reads alone. `--locate trouble` goes further on those attempts: when the
reader copied sentences that are in the document, they stand as the evidence and the scout is
not asked to locate it.

`--describer reader` builds the starting map in a first pass over the document: the reader writes
an index entry for each chunk with only that chunk visible. Rows carry the reads of that pass.

`--nominate` adds a second held-out answer from each map system, named like `static_flat+nominate`.
Before it, the reader names the chunks the question needs with the whole document visible, and
those chunks are suggested after the question. The row carries the reads that naming cost.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from hilda import refine
from hilda.chunking import chunk_document
from hilda.data import join_documents, study_split
from hilda.engine import INPUT_VIEWS, Engine
from hilda.maps import READ_PAGE_BUDGET, ExtractiveDescriber, ReadingDescriber, TextGenerator, build_map
from hilda.prompt import PROMPT_VERSION
from hilda.run import DATASETS, attention_layout, completed, load_model, scored_row
from hilda.types import SYSTEMS, Protocol

DEFAULT_SYSTEMS = 'full,da,static_flat,static_hier,refined_flat'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', choices=DATASETS, default='loogle')
    p.add_argument('--systems', default=DEFAULT_SYSTEMS)
    p.add_argument('--lengths', default='16000,32000,64000')
    p.add_argument('--docs', type=int, default=20, help='documents per length (synthetic) or in total (loogle)')
    p.add_argument('--shard', default='0/1', help='K/N runs every Nth document starting at K')
    p.add_argument('--first-doc', type=int, default=0,
                   help='leave out this many documents from the start, so a later run reads only new ones')
    p.add_argument('--join', type=int, default=1,
                   help='put this many documents in a row into one cache, each question still about one of them')
    p.add_argument('--hold-out-all', action='store_true',
                   help='hold out every question of a document; only for runs without a learned map, '
                        'which have no use for adaptation questions')
    p.add_argument('--split', choices=('dev', 'eval'), default='eval')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--loogle-path', default=None)
    p.add_argument('--filler', choices=('loogle', 'offline'), default='loogle')
    p.add_argument('--input-view', choices=INPUT_VIEWS, default='question',
                   help='how map systems read their instructions, map and question (see hilda.engine)')
    p.add_argument('--describer', choices=('extractive', 'reader'), default='extractive',
                   help='who writes the starting map: keywords pulled from each chunk, or the reader '
                        'in a first pass that reads each chunk once')
    p.add_argument('--scout', default='self', help='self, a model id, or none: who reviews trajectories')
    p.add_argument('--review', choices=('trouble', 'always'), default='trouble')
    p.add_argument('--text-step', choices=('always', 'trouble'), default='always',
                   help="which reviewed attempts PEEK's Distiller and Cartographer run on")
    p.add_argument('--locate', choices=('always', 'trouble'), default='always',
                   help='which reviewed attempts the scout locates the evidence for; under trouble the '
                        'sentences a calm attempt copied are the evidence')
    p.add_argument('--no-survey', action='store_true',
                   help='the scout only locates the evidence for each question and never copies other facts of that kind')
    p.add_argument('--nominate', action='store_true',
                   help='map systems also answer each held-out question with the chunks named for it '
                        'by a call that sees the whole document')
    p.add_argument('--frozen-views', default='hidden',
                   help='extra input views, comma separated, under which map systems answer the held-out '
                        'questions again; refined maps are frozen by then')
    p.add_argument('--max-new-tokens', type=int, default=1024)
    p.add_argument('--input-chunk-tokens', type=int, default=4096,
                   help='tokens per forward pass when reading the document and each question')
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device', default='auto')
    p.add_argument('--out', default='results/study.jsonl')
    args = p.parse_args(argv)
    unknown = set(args.systems.split(',')) - set(SYSTEMS)
    if unknown:
        p.error(f'unknown systems {sorted(unknown)}; choose from {sorted(SYSTEMS)}')
    if args.hold_out_all and any(SYSTEMS[name].refined for name in args.systems.split(',')):
        p.error('--hold-out-all leaves no adaptation questions for a learned map')
    args.extra_views = [v for v in args.frozen_views.split(',') if v and v != args.input_view]
    if set(args.extra_views) - set(INPUT_VIEWS):
        p.error(f'unknown input views in --frozen-views; choose from {INPUT_VIEWS}')
    # how a map system answers the held-out questions: (input view, chunks named first)
    args.heldout_variants = [(args.input_view, False), *((view, False) for view in args.extra_views),
                             *([(args.input_view, True)] if args.nominate else [])]
    args.paired = True
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    maps_out = out.with_suffix('.maps.jsonl')
    done = completed(out)

    model, tokenizer = load_model(args.model, args.dtype, args.device)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def count_tokens(text):
        return len(encode(text))

    systems = [SYSTEMS[name] for name in args.systems.split(',')]
    engine = Engine(model, tokenizer, max_new_tokens=args.max_new_tokens,
                    input_chunk_tokens=args.input_chunk_tokens)
    analyst, scout_engine = TextGenerator(model, tokenizer), None
    if args.scout == 'self':
        scout_engine = engine
    elif args.scout != 'none':
        scout_model, scout_tokenizer = load_model(args.scout, args.dtype, args.device)
        scout_engine = Engine(scout_model, scout_tokenizer, input_chunk_tokens=args.input_chunk_tokens)
        analyst = TextGenerator(scout_model, scout_tokenizer)
    shard, n_shards = (int(x) for x in args.shard.split('/'))
    run_meta = {'model': args.model, 'describer': args.describer, 'prompt_version': PROMPT_VERSION,
                'seed': args.seed, 'split': args.split, 'input_view': args.input_view,
                'scout': args.scout, 'review': args.review, 'text_step': args.text_step, 'locate': args.locate, 'survey': not args.no_survey, 'join': args.join, **attention_layout(model)}

    def row_name(system, view, nominate):
        # a row answered under an extra view, or with chunks named first, is its own system,
        # named like static_flat@hidden or static_flat+nominate
        name = system.name if view == args.input_view else f'{system.name}@{view}'
        return name + '+nominate' if nominate else name

    with out.open('a', encoding='utf-8') as sink, maps_out.open('a', encoding='utf-8') as maps_sink:
        def write(rows):
            sink.write(''.join(json.dumps(row) + '\n' for row in rows))
            sink.flush()

        docs = DATASETS[args.dataset](args, count_tokens)[args.first_doc:]
        for doc in (join_documents(docs, args.join) if args.join > 1 else docs)[shard::n_shards]:
            adapt, held, group = study_split(doc, args.seed)
            if args.hold_out_all:
                adapt, held = [], [*adapt, *held]
            needed = {(doc.id, q.id, s.name) for s in systems for q in ((*adapt, *held) if s.refined else held)}
            needed |= {(doc.id, q.id, row_name(s, view, nominate)) for s in systems if s.protocol is Protocol.MAP
                       for view, nominate in args.heldout_variants for q in held}
            if needed <= done:
                continue
            chunks = chunk_document(doc, encode)
            # the last document's cache has to be gone before the next document is read in,
            # or a long document after a long document runs out of GPU memory
            session = first_pass = scout_session = scout = state = None
            gc.collect()
            torch.cuda.empty_cache()
            session = engine.open_document(doc, chunks)
            first_pass = refine.Scout(session)
            if args.describer == 'reader':
                base = build_map(chunks, ReadingDescriber(first_pass), count_tokens, READ_PAGE_BUDGET)
            else:
                base = build_map(chunks, ExtractiveDescriber(), count_tokens)
            doc_meta = {**run_meta, 'source': doc.source, 'length_bucket': doc.meta.get('bucket'),
                        'n_chunks': len(chunks), 'map_construction_tokens': base.construction_tokens,
                        'map_construction_reads': first_pass.reads_used,
                        'n_adapt': len(adapt), 'n_heldout': len(held)}

            named = {}

            def nominated(question):
                # one call per question, shared by every system that answers with its chunks
                if question.id not in named:
                    scout = refine.Scout(session)
                    named[question.id] = refine.nominate(scout, question, chunks), scout.reads_used
                return named[question.id]

            def answer(question, system, cmap, view=None, nominate=False, **extra):
                view = view or args.input_view
                name = row_name(system, view, nominate)
                asked = question
                if nominate:
                    ids, reads = nominated(question)
                    asked, extra = refine.hinted(question, ids), {**extra, 'nominated': ids, 'nominate_reads': reads}
                trace = session.answer(asked, system, cmap, view)
                print(f'{doc.id} {question.id} {name} {extra.get("phase")}: {trace.stop_reason} '
                      f'{trace.n_generated} tokens, {trace.wall_seconds:.1f}s', flush=True)
                row = scored_row(trace, question, chunks, {**doc_meta, 'group': group.get(question.id), **extra})
                return trace, {**row, 'system': name, 'input_view': view}

            for system in systems:
                if not system.refined:
                    cmap = base if system.protocol is Protocol.MAP else None
                    for view, nominate in args.heldout_variants if cmap else args.heldout_variants[:1]:
                        for question in held:
                            if (doc.id, question.id, row_name(system, view, nominate)) not in done:
                                write([answer(question, system, cmap, view, nominate, phase='heldout')[1]])
                    continue
                # the map evolves across adaptation questions, so a refined system's rows for a
                # document are written together and a killed job redoes the whole sequence
                if all((doc.id, q.id, system.name) in done for q in (*adapt, *held)):
                    continue
                scout = None
                if scout_engine is not None:
                    if scout_session is None:
                        scout_session = session if scout_engine is engine else scout_engine.open_document(doc, chunks)
                    scout = refine.Scout(scout_session)
                state = refine.start(base, analyst, count_tokens, scout=scout, survey=not args.no_survey)
                tokens_before, reads_before = analyst.tokens_used, analyst.reads_used
                rows = []
                for step, question in enumerate(adapt):
                    trace, row = answer(question, system, state.cmap, phase='adapt', adapt_step=step)
                    troubled = refine.needs_review(trace)
                    reviewed = args.review == 'always' or troubled
                    if reviewed:
                        refine.update(state, question, trace, chunks, distill=troubled or args.text_step == 'always',
                                      reader_evidence=args.locate == 'trouble' and not troubled)
                    rows.append({**row, 'reviewed': reviewed})
                rows += [answer(question, system, state.cmap, view, nominate, phase='heldout')[1]
                         for view, nominate in args.heldout_variants for question in held]
                # analyst reads are text-only calls; scout reads are made with the document visible,
                # on the scout's model, after one prefill of the document unless the scout is the reader
                cost = dict(
                    refine_tokens_total=analyst.tokens_used - tokens_before,
                    refine_reads_total=analyst.reads_used - reads_before,
                    scout_tokens_total=scout.tokens_used if scout else 0,
                    scout_reads_total=scout.reads_used if scout else 0,
                    scout_prefill_tokens=len(scout_session.prefix.ids) if scout and scout_engine is not engine else 0,
                    n_reviews=len(state.log), n_surveys=sum(bool(u['surveyed']) for u in state.log),
                    n_distilled=sum(u['distilled'] for u in state.log),
                    n_located_by_scout=sum(u['located_by'] == 'scout' for u in state.log),
                )
                write([{**row, **cost} for row in rows])
                maps_sink.write(json.dumps(dict(
                    doc_id=doc.id, system=system.name, model=args.model, input_view=args.input_view,
                    scout=args.scout, review=args.review, **cost, notes=state.cmap.notes,
                    peek_map=state.policy.current_map_text, scores=state.policy.scores, updates=state.log,
                )) + '\n')
                maps_sink.flush()


if __name__ == '__main__':
    main()
