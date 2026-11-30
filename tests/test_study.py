import copy
import json
import weakref

import pytest
import torch

from hilda.data import join_documents, make_document, study_split
from hilda.data.synthetic import offline_filler
from hilda.prompt import build_suffix
from hilda.types import SYSTEMS, Protocol
from tests.test_engine import build, comparable, corrupt
from tests.tiny_models import SMOL, tiny_llama, tokenizer


def paired_document(seed=3):
    return make_document(seed, 4000, 8, offline_filler(80, seed), paired=True)


def test_paired_documents_add_a_reverse_question_over_the_same_evidence():
    plain = make_document(3, 4000, 8, offline_filler(80, 3))
    paired = paired_document()

    assert paired.text == plain.text
    forward = [q for q in paired.questions if paired.meta['directions'][q.id] == 'forward']
    assert tuple(forward) == plain.questions
    by_id = {q.id: q for q in paired.questions}
    for q in forward:
        reverse = by_id[q.id + 'r']
        assert reverse.evidence == q.evidence and reverse.answers != q.answers
        assert q.answers[0] in reverse.text and reverse.answers[0] in q.text
        assert reverse.answers[0] in paired.text


def test_the_study_split_holds_out_revisited_and_unvisited_chains_in_both_directions():
    doc = paired_document()
    adapt, held, group = study_split(doc)
    chain, direction = doc.meta['chains'], doc.meta['directions']

    assert len(adapt) == 4 and len(held) == 8
    assert {q.id for q in adapt}.isdisjoint(q.id for q in held)
    adapted = {chain[q.id] for q in adapt}
    revisit = [q for q in held if group[q.id] == 'revisit']
    shift = [q for q in held if group[q.id] == 'shift']
    assert {chain[q.id] for q in revisit} == adapted
    assert {chain[q.id] for q in shift}.isdisjoint(adapted)
    for questions in (adapt, revisit, shift):
        assert sorted(direction[q.id] for q in questions) == ['forward', 'forward', 'reverse', 'reverse']
    assert study_split(doc) == (adapt, held, group)


def test_documents_without_chains_split_their_questions_in_half():
    doc = make_document(3, 4000, 8, offline_filler(80, 3))
    adapt, held, group = study_split(doc)
    assert len(adapt) == 4 and len(held) == 4
    assert set(group.values()) == {'unpaired'}


def test_joined_documents_keep_every_question_with_its_evidence_in_place():
    docs = [make_document(seed, 4000, 8, offline_filler(80, seed)) for seed in (3, 4, 5, 6, 7)]

    first, second = join_documents(docs, 2)

    assert first.id == f'{docs[0].id}+{docs[1].id}' and second.id == f'{docs[2].id}+{docs[3].id}'
    for joined, pair in ((first, docs[:2]), (second, docs[2:4])):
        assert all(doc.text in joined.text for doc in pair)
        originals = [(doc, q) for doc in pair for q in doc.questions]
        assert [q.id for q in joined.questions] == [q.id for _, q in originals]
        for moved, (doc, q) in zip(joined.questions, originals):
            assert q.evidence and len(moved.evidence) == len(q.evidence)
            assert ([joined.text[a:b] for a, b in moved.evidence] == [doc.text[a:b] for a, b in q.evidence])


def test_a_map_system_reading_its_input_hidden_never_depends_on_chunk_content():
    engine, doc, chunks, cmap = build('gemma4', 'google/gemma-4-E2B-it')
    session = engine.open_document(doc, chunks)
    question = doc.questions[0]
    prefix_len = len(session.prefix.ids)
    chunk_positions = torch.zeros(prefix_len, dtype=torch.bool)
    for start, end in session.prefix.chunk_spans.values():
        chunk_positions[start:end] = True

    for system in (s for s in SYSTEMS.values() if s.protocol is Protocol.MAP):
        clean = session.answer(question, system, cmap, 'hidden')
        intact = copy.deepcopy(session.cache)
        with torch.inference_mode():
            corrupt(session.cache, chunk_positions, sliding_only=False)
        assert comparable(session.answer(question, system, cmap, 'hidden')) == comparable(clean)
        session.cache = intact

        n = clean.suffix_tokens
        visible = prefix_len - int(chunk_positions.sum())
        assert clean.input_attended == n * visible + n * (n + 1) // 2
        opened = session.answer(question, system, cmap)
        assert opened.input_attended == n * prefix_len + n * (n + 1) // 2
        a = build_suffix(engine.tokenizer, prefix_len, system, cmap, question).question_start
        b = n - a
        mixed = session.answer(question, system, cmap, 'question')
        assert 0 < a < n
        assert mixed.input_attended == a * visible + a * (a + 1) // 2 + b * (prefix_len + a) + b * (b + 1) // 2
        assert clean.input_attended < mixed.input_attended < opened.input_attended

    for name in ('full', 'da'):
        assert comparable(session.answer(question, SYSTEMS[name], None, 'hidden')) == \
            comparable(session.answer(question, SYSTEMS[name], None))


def test_the_study_command_adapts_refined_maps_then_holds_out_and_resumes(tmp_path, monkeypatch):
    from hilda import refine
    from hilda.study import main

    monkeypatch.setattr(refine, 'DISTILLER_TOKENS', 4)
    monkeypatch.setattr(refine, 'CARTOGRAPHER_TOKENS', 4)
    monkeypatch.setattr(refine, 'LOCATE_TOKENS', 4)
    monkeypatch.setattr(refine, 'SURVEY_TOKENS', 4)
    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / 'study.jsonl'
    argv = ['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2',
            '--shard', '1/2', '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32',
            '--filler', 'offline', '--systems', ','.join(SYSTEMS), '--review', 'always', '--out', str(out)]

    main(argv)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len({r['doc_id'] for r in rows}) == 1
    by_system = {}
    for r in rows:
        by_system.setdefault(r['system'], []).append(r)
    maps_only = {name for name, spec in SYSTEMS.items() if spec.protocol is Protocol.MAP}
    assert set(by_system) == set(SYSTEMS) | {f'{name}@hidden' for name in maps_only}
    for name, group in by_system.items():
        base_name, _, view = name.partition('@')
        phases = [r['phase'] for r in group]
        if SYSTEMS[base_name].refined and not view:
            assert phases == ['adapt'] * 4 + ['heldout'] * 8
            assert [r['adapt_step'] for r in group[:4]] == [0, 1, 2, 3]
            assert all(r['reviewed'] for r in group[:4])
        else:
            assert phases == ['heldout'] * 8
        if SYSTEMS[base_name].refined:
            assert all(r['n_reviews'] == 4 and r['scout_reads_total'] > 0 and r['refine_reads_total'] > 0 for r in group)
            assert all(r['scout_prefill_tokens'] == 0 and r['scout'] == 'self' for r in group)
        assert {r['group'] for r in group if r['phase'] == 'heldout'} == {'revisit', 'shift'}
        assert all(r['input_view'] == (view or 'question') and r['split'] == 'eval' for r in group)
    held = {r['question_id'] for r in by_system['full']}
    assert all({r['question_id'] for r in g if r['phase'] == 'heldout'} == held for g in by_system.values())
    question_view, hidden_view = by_system['static_flat'][0], by_system['static_flat@hidden'][0]
    assert hidden_view['attended_input'] < question_view['attended_input'] < by_system['full'][0]['attended_input'] * 40

    maps = [json.loads(line) for line in out.with_suffix('.maps.jsonl').read_text().splitlines()]
    assert sorted(m['system'] for m in maps) == ['refined_flat', 'refined_hier']
    assert all(len(m['updates']) == 4 and m['peek_map'].startswith('## CONTEXT ROADMAP') for m in maps)

    main(argv)
    assert len(out.read_text().splitlines()) == len(rows)


def test_the_text_step_can_be_kept_for_attempts_that_struggled(tmp_path, monkeypatch):
    from hilda import refine
    from hilda.study import main

    monkeypatch.setattr(refine, 'LOCATE_TOKENS', 4)
    monkeypatch.setattr(refine, 'SURVEY_TOKENS', 4)
    monkeypatch.setattr(refine, 'needs_review', lambda trace: False)
    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / 'study.jsonl'

    main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2', '--shard', '1/2',
          '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32', '--filler', 'offline',
          '--systems', 'refined_flat', '--frozen-views', '', '--review', 'always', '--text-step', 'trouble',
          '--locate', 'trouble', '--out', str(out)])

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 12 and all(r['text_step'] == 'trouble' and r['locate'] == 'trouble' for r in rows)
    assert all(0 <= r['n_located_by_scout'] <= 4 for r in rows)
    assert all(r['n_reviews'] == 4 and r['n_distilled'] == 0 for r in rows)
    assert all(r['scout_reads_total'] > 0 and r['refine_reads_total'] == 0 for r in rows)


def test_naming_chunks_first_adds_a_held_out_answer_that_pays_for_the_naming(tmp_path, monkeypatch):
    from hilda import refine
    from hilda.study import main

    def first_chunk(scout, question, chunks):
        scout('Which magic chunks answer this?', 2)
        return [chunks[0].id]

    monkeypatch.setattr(refine, 'nominate', first_chunk)
    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / 'study.jsonl'
    argv = ['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2', '--shard', '1/2',
            '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32', '--filler', 'offline',
            '--systems', 'full,static_flat', '--frozen-views', '', '--nominate', '--out', str(out)]

    main(argv)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    by_system = {}
    for r in rows:
        by_system.setdefault(r['system'], []).append(r)
    counts = {name: len(group) for name, group in by_system.items()}
    assert counts == {'full': 8, 'static_flat': 8, 'static_flat+nominate': 8}
    plain, named = by_system['static_flat'], by_system['static_flat+nominate']
    assert [r['question_id'] for r in named] == [r['question_id'] for r in plain]
    assert all(r['nominated'] == [1] and r['nominate_reads'] > 0 for r in named)
    assert all('nominate_reads' not in r for r in plain)
    assert all(n['question_text'] == p['question_text'] and n['suffix_tokens'] > p['suffix_tokens']
               for n, p in zip(named, plain))

    main(argv)
    assert len(out.read_text().splitlines()) == len(rows)


def test_a_first_pass_map_is_built_from_the_document_cache_and_its_reads_are_recorded(tmp_path):
    from hilda.study import main

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    rows = {}
    for describer in ('extractive', 'reader'):
        out = tmp_path / f'{describer}.jsonl'
        main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2', '--shard', '1/2',
              '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32', '--filler', 'offline',
              '--systems', 'static_flat', '--frozen-views', '', '--describer', describer, '--out', str(out)])
        rows[describer] = [json.loads(line) for line in out.read_text().splitlines()]

    assert all(r['describer'] == 'extractive' and r['map_construction_reads'] == 0 for r in rows['extractive'])
    assert all(r['describer'] == 'reader' and r['map_construction_reads'] > 0 for r in rows['reader'])
    assert all(r['map_construction_tokens'] > 0 for r in rows['reader'])
    assert len(rows['reader']) == len(rows['extractive']) == 8


def test_study_releases_the_previous_cache_before_prefilling_the_next_document(tmp_path, monkeypatch):
    from hilda import engine, study

    tok = tokenizer(SMOL)
    model = tiny_llama(len(tok))
    monkeypatch.setattr(study, 'load_model', lambda *args: (model, tok))
    new_cache = engine.new_cache
    caches = []

    def allocate_cache(model):
        assert all(cache() is None for cache in caches), 'previous document cache is still live'
        cache = new_cache(model)
        caches.append(weakref.ref(cache))
        return cache

    monkeypatch.setattr(engine, 'new_cache', allocate_cache)
    study.main(['--model', 'tiny', '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2',
                '--max-new-tokens', '1', '--filler', 'offline', '--systems', 'quick_flat',
                '--frozen-views', '', '--out', str(tmp_path / 'study.jsonl')])
    assert len(caches) == 2


def test_a_later_run_can_leave_out_the_documents_an_earlier_run_read(tmp_path):
    from hilda.study import main

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    docs = {}
    for first in (0, 1):
        out = tmp_path / f'from{first}.jsonl'
        main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '3',
              '--first-doc', str(first), '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32',
              '--filler', 'offline', '--systems', 'static_flat', '--frozen-views', '', '--out', str(out)])
        docs[first] = list(dict.fromkeys(json.loads(line)['doc_id'] for line in out.read_text().splitlines()))

    assert len(docs[0]) == 3
    assert docs[1] == docs[0][1:]


def test_a_run_can_hold_several_documents_in_one_cache(tmp_path):
    from hilda.study import main

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    rows = {}
    for join in (1, 2):
        out = tmp_path / f'join{join}.jsonl'
        main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2',
              '--join', str(join), '--hold-out-all', '--max-new-tokens', '4', '--device', 'cpu',
              '--dtype', 'float32', '--filler', 'offline', '--systems', 'static_flat', '--frozen-views', '',
              '--out', str(out)])
        rows[join] = [json.loads(line) for line in out.read_text().splitlines()]

    single_docs = list(dict.fromkeys(r['doc_id'] for r in rows[1]))
    assert {r['doc_id'] for r in rows[2]} == {'+'.join(single_docs)}
    asked = {r['question_id'] for r in rows[2]}
    assert {r['question_id'] for r in rows[1]} <= asked
    assert all(any(q.startswith(doc) for q in asked) for doc in single_docs)
    assert rows[2][0]['n_chunks'] > max(r['n_chunks'] for r in rows[1])
    assert all(r['gold_chunks'] for r in rows[2])


def test_a_run_without_a_learned_map_can_hold_out_every_question(tmp_path):
    from hilda.study import main, parse_args

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    runs = {}
    for flag in ((), ('--hold-out-all',)):
        out = tmp_path / f'run{len(flag)}.jsonl'
        main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '1',
              '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32', '--filler', 'offline',
              '--systems', 'static_flat', '--frozen-views', '', *flag, '--out', str(out)])
        runs[bool(flag)] = [json.loads(line) for line in out.read_text().splitlines()]

    some, every = runs[False], runs[True]
    assert all(r['phase'] == 'heldout' for r in every)
    assert some[0]['n_adapt'] > 0 and every[0]['n_adapt'] == 0
    assert len({r['question_id'] for r in every}) == len(every) == len(some) + some[0]['n_adapt']
    assert {r['question_id'] for r in some} < {r['question_id'] for r in every}
    with pytest.raises(SystemExit):
        parse_args(['--model', 'm', '--systems', 'refined_flat', '--hold-out-all'])


def test_reading_the_input_in_small_steps_gives_the_same_answers():
    engine, doc, chunks, cmap = build('gemma4', 'google/gemma-4-E2B-it')
    whole = engine.open_document(doc, chunks)
    engine.input_chunk_tokens = 37
    stepped = engine.open_document(doc, chunks)
    for system in SYSTEMS.values():
        for hide in ('open', 'hidden', 'question'):
            engine.input_chunk_tokens = 4096
            expected = comparable(whole.answer(doc.questions[0], system, cmap, hide))
            engine.input_chunk_tokens = 37
            assert comparable(stepped.answer(doc.questions[0], system, cmap, hide)) == expected


def test_asking_with_the_document_visible_counts_its_reads_and_leaves_the_cache_at_the_prefix():
    engine, doc, chunks, cmap = build('gemma4', 'google/gemma-4-E2B-it')
    session = engine.open_document(doc, chunks)
    before = comparable(session.answer(doc.questions[0], SYSTEMS['full'], None))
    prefix_len = len(session.prefix.ids)

    reply, tokens, reads = session.ask('Where is the reactor mentioned?', 5)

    assert isinstance(reply, str) and session.cache.get_seq_length() == prefix_len
    n_input = tokens - 5
    assert 0 < n_input < 40
    assert reads == sum(prefix_len + i for i in range(1, tokens + 1))
    assert comparable(session.answer(doc.questions[0], SYSTEMS['full'], None)) == before


def test_asking_with_only_some_chunks_visible_never_depends_on_the_hidden_ones():
    engine, doc, chunks, cmap = build('gemma4', 'google/gemma-4-E2B-it')
    session = engine.open_document(doc, chunks)
    prefix_len = len(session.prefix.ids)
    shown = [chunks[0].id, chunks[1].id]
    hidden = torch.zeros(prefix_len, dtype=torch.bool)
    for chunk_id, (start, end) in session.prefix.chunk_spans.items():
        if chunk_id not in shown:
            hidden[start:end] = True

    reply, tokens, reads = session.ask('Where is the reactor mentioned?', 5, chunks=shown)
    assert reads == sum(prefix_len - int(hidden.sum()) + i for i in range(1, tokens + 1))
    assert reads < session.ask('Where is the reactor mentioned?', 5)[2]

    with torch.inference_mode():
        corrupt(session.cache, hidden, sliding_only=False)
    assert session.ask('Where is the reactor mentioned?', 5, chunks=shown) == (reply, tokens, reads)
    assert session.cache.get_seq_length() == prefix_len
