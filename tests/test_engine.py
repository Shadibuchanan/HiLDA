import copy
import json
from dataclasses import asdict

import pytest
import torch

from hilda.chunking import chunk_document
from hilda.controller import CONTROLLERS
from hilda.engine import Engine, forward, kv_mask, new_cache, prefill
from hilda.maps import ExtractiveDescriber, build_map
from hilda.prompt import build_suffix
from hilda.types import SYSTEMS, Layout, Protocol
from tests.tiny_models import GEMMA4, SMOL, TINY_MODELS, make_document, tiny_llama, tokenizer

PROMPT_LEN = 48
# chunk 3 ends inside the last sliding window, so sliding layers also hold hidden positions
SPANS = {1: (4, 16), 2: (16, 28), 3: (28, 46)}


def corrupt(cache, hidden, sliding_only):
    gen = torch.Generator().manual_seed(1)
    touched = 0
    for layer in cache.layers:
        if not layer.is_initialized or (sliding_only and not layer.is_sliding):
            continue
        seq, held = layer.get_seq_length(), layer.keys.shape[-2]
        idx = hidden[seq - held:seq].nonzero().squeeze(1)
        for states in (layer.keys, layer.values):
            noise = torch.randn(states[..., idx, :].shape, generator=gen) * 10
            states[..., idx, :] = noise
        touched += idx.numel()
    assert touched > 0
    return cache


@pytest.mark.parametrize('arch,sliding_only', [
    ('llama', False), ('gemma3', False), ('gemma3', True), ('gemma4', False), ('gemma4', True),
])
def test_hidden_kv_positions_cannot_influence_the_next_token(arch, sliding_only):
    model = TINY_MODELS[arch](128)
    prompt = torch.randint(0, 128, (PROMPT_LEN,), generator=torch.Generator().manual_seed(0)).tolist()
    clean = new_cache(model)
    with torch.inference_mode():
        prefill(model, prompt, clean, chunk_tokens=20)

    controller = CONTROLLERS[Protocol.DA](SPANS, {}, 16)
    controller.step('<focus magic_chunks="2">')
    mask = kv_mask(controller, PROMPT_LEN + 1)
    assert not mask.all()

    corrupted = corrupt(copy.deepcopy(clean), ~mask, sliding_only)
    with torch.inference_mode():
        expected = forward(model, [7], copy.deepcopy(clean), mask)
        masked = forward(model, [7], copy.deepcopy(corrupted), mask)
        unmasked = forward(model, [7], copy.deepcopy(corrupted), kv_mask(None, PROMPT_LEN + 1))
        unmasked_clean = forward(model, [7], copy.deepcopy(clean), kv_mask(None, PROMPT_LEN + 1))

    torch.testing.assert_close(masked, expected, atol=1e-6, rtol=0)
    assert (unmasked - unmasked_clean).abs().max() > 1e-3, 'corruption at attended positions must show'


def comparable(trace):
    row = asdict(trace)
    del row['wall_seconds']
    return row


def build(arch, tok_name, max_new_tokens=6):
    tok = tokenizer(tok_name)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    doc = make_document()
    chunks = chunk_document(doc, encode, target_tokens=60, max_tokens=80)
    cmap = build_map(chunks, ExtractiveDescriber(), lambda t: len(encode(t)))
    assert len(cmap.pages) >= 2
    return Engine(TINY_MODELS[arch](len(tok)), tok, max_new_tokens=max_new_tokens), doc, chunks, cmap


@pytest.mark.parametrize('arch,tok_name', [('llama', SMOL), ('gemma4', GEMMA4)])
def test_reused_prefix_answers_exactly_like_a_fresh_session(arch, tok_name):
    engine, doc, chunks, cmap = build(arch, tok_name)
    first, second = doc.questions

    reused = engine.open_document(doc, chunks)
    for system in SYSTEMS.values():
        reused.answer(first, system, cmap)
    after_reuse = [comparable(reused.answer(second, s, cmap)) for s in SYSTEMS.values()]

    fresh = engine.open_document(doc, chunks)
    assert after_reuse == [comparable(fresh.answer(second, s, cmap)) for s in SYSTEMS.values()]


def test_accounting_matches_each_system_initial_visibility():
    engine, doc, chunks, cmap = build('llama', SMOL)
    session = engine.open_document(doc, chunks)
    question = doc.questions[0]
    hidden_chunks = sum(e - s for s, e in session.prefix.chunk_spans.values())

    for system in SYSTEMS.values():
        trace = session.answer(question, system, cmap)
        suffix = build_suffix(engine.tokenizer, trace.prefix_tokens, system, cmap, question)
        hidden_pages = sum(e - s for s, e in suffix.page_spans.values())
        steps = sum(trace.steps_by_mode.values())
        kv_lens = [trace.prefix_tokens + trace.suffix_tokens + i for i in range(1, steps + 1)]

        assert trace.full_attention_tokens == sum(kv_lens)
        expected_mode, hidden = {
            (Protocol.DIRECT, Layout.NONE): ('direct', 0),
            (Protocol.DA, Layout.NONE): ('global', 0),
            (Protocol.MAP, Layout.FLAT): ('local', hidden_chunks),
            (Protocol.MAP, Layout.HIERARCHICAL): ('local', hidden_chunks + hidden_pages),
        }[system.protocol, system.layout]
        assert trace.steps_by_mode == {expected_mode: steps}
        assert trace.attended_by_mode == {expected_mode: sum(kv_lens) - steps * hidden}
        assert (trace.map_tokens > 0) == (system.protocol is Protocol.MAP)
        if system.name == 'full':
            assert trace.attended_blocks == sum(-(-n // 16) for n in kv_lens)


class Scripted(torch.nn.Module):
    # forces a scripted response from a random model so the engine sees real tags
    def __init__(self, model, script):
        super().__init__()
        self.model = model
        self.script = script
        self.generation_config = model.generation_config
        self.config = model.config
        self.i = 0

    @property
    def device(self):
        return self.model.device

    def forward(self, **kwargs):
        out = self.model(**kwargs)
        if kwargs['input_ids'].shape[1] > 1:
            self.i = 0
        if self.i < len(self.script):
            out.logits[..., self.script[self.i]] += 1e4
            self.i += 1
        return out


def test_generated_tags_drive_masks_and_trace_fields():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    script = '<route page="1">p<focus magic_chunks="2, 99">read</focus></route><local>ok</local><answer> Ivo Brandt </answer>'
    engine.model = Scripted(engine.model, engine.tokenizer.encode(script, add_special_tokens=False))
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['static_hier'], cmap)

    assert trace.response == script
    assert trace.stop_reason == 'answer'
    assert trace.answer == 'Ivo Brandt'
    assert trace.routed_pages == [1]
    assert trace.focused_chunks == [2]
    assert not trace.used_global
    assert {'route', 'focus', 'local'} <= set(trace.steps_by_mode)
    focus = next(e for e in trace.tag_events if e.tag == 'focus')
    assert focus.ids == (2, 99) and focus.invalid_ids == (99,)


def test_global_fallback_attends_to_everything():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    script = '<global>look</global><answer>x</answer>'
    engine.model = Scripted(engine.model, engine.tokenizer.encode(script, add_special_tokens=False))
    session = engine.open_document(doc, chunks)
    trace = session.answer(doc.questions[0], SYSTEMS['static_flat'], cmap)
    hidden_chunks = sum(e - s for s, e in session.prefix.chunk_spans.values())

    assert trace.used_global
    assert set(trace.steps_by_mode) == {'global', 'local'}
    local_steps = trace.steps_by_mode['local']
    assert sum(trace.attended_by_mode.values()) == trace.full_attention_tokens - local_steps * hidden_chunks


def test_focusing_every_chunk_counts_as_global():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    every = ','.join(str(c.id) for c in chunks)
    script = f'<focus magic_chunks="{every}">look</focus><answer>x</answer>'
    engine.model = Scripted(engine.model, engine.tokenizer.encode(script, add_special_tokens=False))
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['static_flat'], cmap)

    assert trace.used_global
    assert 'global' in trace.steps_by_mode


def test_a_quick_answer_is_written_with_its_opened_chunks_still_visible():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    answer = '<answer> Ivo Brandt </answer>'
    script = f'<focus magic_chunks="2">{answer}'
    engine.model = Scripted(engine.model, engine.tokenizer.encode(script, add_special_tokens=False))
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['quick_flat'], cmap)

    assert trace.stop_reason == 'answer'
    assert trace.answer == 'Ivo Brandt'
    assert trace.focused_chunks == [2]
    assert not trace.used_global
    assert trace.steps_by_mode['focus'] >= len(engine.tokenizer.encode(answer, add_special_tokens=False)) - 1


def test_a_focus_with_reach_logs_every_chunk_it_made_visible():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    script = '<focus magic_chunks="2"><answer> Ivo Brandt </answer>'
    engine.model = Scripted(engine.model, engine.tokenizer.encode(script, add_special_tokens=False))
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['quick_reach1'], cmap)

    assert trace.focused_chunks == [1, 2, 3]
    assert [e.ids for e in trace.tag_events if e.tag == 'focus' and not e.closing] == [(2,)]
    assert trace.stop_reason == 'answer'


def test_a_trace_carries_the_probability_of_every_written_token_and_where_the_answer_starts():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=200)
    opening = '<focus magic_chunks="2"><answer>'
    script = engine.tokenizer.encode(f'{opening} Ivo Brandt </answer>', add_special_tokens=False)
    engine.model = Scripted(engine.model, script)
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['quick_flat'], cmap)

    assert len(trace.token_logprobs) == trace.n_generated == len(script)
    assert all(abs(p) < 1e-3 for p in trace.token_logprobs), 'a scripted token has probability one'
    assert trace.answer_step == len(engine.tokenizer.encode(opening, add_special_tokens=False))


def test_an_unscripted_token_is_logged_with_a_probability_below_one():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=6)
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['full'], cmap)

    assert len(trace.token_logprobs) == trace.n_generated
    assert all(p < 0 for p in trace.token_logprobs)
    assert trace.answer_step is None


def test_a_repeating_response_stops_as_a_loop():
    engine, doc, chunks, cmap = build('llama', SMOL, max_new_tokens=600)
    script = engine.tokenizer.encode('Chunk 1: No.\n' * 80, add_special_tokens=False)
    engine.model = Scripted(engine.model, script)
    trace = engine.open_document(doc, chunks).answer(doc.questions[0], SYSTEMS['static_flat'], cmap)

    assert trace.stop_reason == 'loop'
    assert trace.n_generated < len(script)


def test_loading_refuses_a_checkpoint_missing_language_weights(tmp_path):
    from safetensors.torch import load_file, save_file

    from hilda.run import load_model

    tok = tokenizer(SMOL)
    tiny_llama(len(tok)).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    load_model(str(tmp_path), 'float32', 'cpu')

    weights = load_file(tmp_path / 'model.safetensors')
    del weights['model.layers.0.self_attn.q_proj.weight']
    save_file(weights, tmp_path / 'model.safetensors', metadata={'format': 'pt'})
    with pytest.raises(RuntimeError, match='language-model weights uninitialized'):
        load_model(str(tmp_path), 'float32', 'cpu')


def test_cli_writes_one_line_per_question_and_system_and_resumes(tmp_path):
    pytest.importorskip('hilda.metrics')
    from hilda.run import main

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / 'run.jsonl'
    argv = ['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '1',
            '--systems', 'full,da,static_flat,static_hier', '--max-new-tokens', '4',
            '--device', 'cpu', '--dtype', 'float32', '--filler', 'offline', '--out', str(out)]

    main(argv)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    keys = {(r['doc_id'], r['question_id'], r['system']) for r in rows}
    n_questions = len({(r['doc_id'], r['question_id']) for r in rows})
    assert len(rows) == len(keys) == n_questions * 4
    assert {r['system'] for r in rows} == {'full', 'da', 'static_flat', 'static_hier'}

    from hilda.report import aggregate
    groups = {(r['dataset'], r['bucket'], r['system']) for r in aggregate(rows, 10)}
    assert ('synthetic', '4K', 'static_hier') in groups

    main(argv)
    assert len(out.read_text().splitlines()) == len(rows)

    lines = out.read_text().splitlines()
    out.write_text('\n'.join(lines[:-1]) + '\n' + lines[-1][:20])
    main(argv)
    resumed = [json.loads(line) for line in out.read_text().splitlines()]
    assert {(r['doc_id'], r['question_id'], r['system']) for r in resumed} == keys
    assert len(resumed) == len(rows)


def test_rescoring_restores_scores_from_rebuilt_questions(tmp_path):
    from hilda.rescore import main as rescore
    from hilda.run import main

    tok = tokenizer(SMOL)
    model_dir = tmp_path / 'tiny'
    tiny_llama(len(tok)).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / 'run.jsonl'
    main(['--model', str(model_dir), '--dataset', 'synthetic', '--lengths', '4000', '--docs', '2',
          '--systems', 'full,static_hier', '--max-new-tokens', '4', '--device', 'cpu', '--dtype', 'float32',
          '--filler', 'offline', '--out', str(out)])
    fresh = out.read_text().splitlines()

    stale = []
    for line in fresh:
        row = json.loads(line)
        del row['gold_answers'], row['question_kind'], row['input_attended'], row['attended_input']
        row['correct'], row['em'] = not row['correct'], 0.5
        stale.append(json.dumps(row))
    out.write_text(''.join(line + chr(10) for line in stale))

    rescore([str(out)])
    assert [json.loads(line) for line in out.read_text().splitlines()] == [json.loads(line) for line in fresh]
