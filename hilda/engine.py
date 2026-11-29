from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from hilda.controller import CONTROLLERS, Controller, with_neighbours
from hilda.prompt import Prefix, build_prefix, build_suffix, build_text_suffix
from hilda.types import Chunk, ContextMap, Document, Protocol, Question, SystemSpec, Trace

# how a map system reads its instructions, map and question before it answers:
#   open      with the whole document visible
#   hidden    with every chunk hidden, so chunk content is learned only by opening chunks
#   question  instructions and map with chunks hidden, the question with the document visible
INPUT_VIEWS = ('open', 'hidden', 'question')

ANSWER = re.compile(r'<answer>(.*?)(?:</answer>|\Z)', re.S)


def new_cache(model) -> DynamicCache:
    # past recording lets sliding-window layers roll back to the prefix after each
    # question; they still keep only the window once `crop` trims them
    cache = DynamicCache(config=model.config)
    cache.activate_past_recording()
    return cache


def crop_to(cache: DynamicCache, length: int) -> None:
    cache.crop(length - cache.get_seq_length())


def forward(model, ids, cache: DynamicCache, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
    # kv_mask is the 1D mask over every cached position plus the new ones (True = attended);
    # positions come from the cache length, never from the mask, so hiding a span
    # leaves every position id where it was
    past = cache.get_seq_length()
    input_ids = torch.as_tensor(ids, device=model.device).view(1, -1)
    out = model(
        input_ids=input_ids,
        position_ids=torch.arange(past, past + input_ids.shape[1], device=model.device)[None],
        attention_mask=None if kv_mask is None else kv_mask[None].to(model.device),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    return out.logits[0, -1]


def prefill(model, ids, cache: DynamicCache, chunk_tokens: int = 4096) -> torch.Tensor:
    # trims sliding-window layers to the window after each chunk, so it is only for the
    # shared prefix: whatever it prefills can no longer be cropped away
    for start in range(0, len(ids), chunk_tokens):
        logits = forward(model, ids[start:start + chunk_tokens], cache)
        cache.crop(0)
    return logits


def kv_mask(controller: Controller | None, kv_len: int, device=None) -> torch.Tensor:
    if controller is None:
        return torch.ones(kv_len, dtype=torch.bool, device=device)
    return controller.get_mask(kv_len, device=device)


def kept_blocks(mask: torch.Tensor, block_size: int) -> int:
    padded = F.pad(mask, (0, -mask.numel() % block_size), value=False)
    return int(padded.view(-1, block_size).any(dim=1).sum())


class _StreamText:
    # decodes the whole response each step so multi-token characters and
    # space-prefixed tokens come out exactly as the full decode would
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.text = ''

    def push(self, token: int) -> str:
        self.ids.append(token)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith('�'):
            return ''
        delta, self.text = text[len(self.text):], text
        return delta


class Engine:
    def __init__(self, model, tokenizer, max_new_tokens: int = 1024, block_size: int = 16,
                 input_chunk_tokens: int = 4096):
        # input_chunk_tokens bounds the attention buffer of one forward pass; a smaller value
        # reads the same tokens in more steps, for GPUs with little free memory
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.block_size = block_size
        self.input_chunk_tokens = input_chunk_tokens
        eos = model.generation_config.eos_token_id
        self.stop_ids = {tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}

    @torch.inference_mode()
    def open_document(self, doc: Document, chunks: list[Chunk]) -> DocumentSession:
        prefix = build_prefix(self.tokenizer, chunks)
        cache = new_cache(self.model)
        prefill(self.model, list(prefix.ids), cache, self.input_chunk_tokens)
        return DocumentSession(self, doc, prefix, cache)


@dataclass
class DocumentSession:
    engine: Engine
    doc: Document
    prefix: Prefix
    cache: DynamicCache

    @torch.inference_mode()
    def ask(self, text: str, max_new_tokens: int, chunks: Sequence[int] | None = None) -> tuple[str, int, int]:
        """Greedy reply to free text with the whole document visible, or only the given chunks of it.

        Returns the reply, the tokens processed, and the KV reads. The cache is left at the prefix.
        """
        engine, model = self.engine, self.engine.model
        ids = build_text_suffix(engine.tokenizer, text)
        out = _StreamText(engine.tokenizer)
        prefix_len = len(self.prefix.ids)
        visible = torch.ones(prefix_len, dtype=torch.bool)
        if chunks is not None:
            for chunk_id, (start, end) in self.prefix.chunk_spans.items():
                if chunk_id not in chunks:
                    visible[start:end] = False
        n_hidden = prefix_len - int(visible.sum())

        def mask(kv_len: int) -> torch.Tensor | None:
            return F.pad(visible, (0, kv_len - prefix_len), value=True) if n_hidden else None

        reads = 0
        try:
            for start in range(0, len(ids), engine.input_chunk_tokens):
                part = list(ids[start:start + engine.input_chunk_tokens])
                before = self.cache.get_seq_length()
                logits = forward(model, part, self.cache, mask(before + len(part)))
                reads += len(part) * (before - n_hidden) + len(part) * (len(part) + 1) // 2
            while len(out.ids) < max_new_tokens:
                token = int(logits.argmax())
                if token in engine.stop_ids:
                    break
                out.push(token)
                reads += self.cache.get_seq_length() + 1 - n_hidden
                logits = forward(model, [token], self.cache, mask(self.cache.get_seq_length() + 1))
        finally:
            crop_to(self.cache, len(self.prefix.ids))
        return out.text, len(ids) + len(out.ids), reads

    @torch.inference_mode()
    def answer(self, question: Question, system: SystemSpec, cmap: ContextMap | None,
               input_view: str = 'open') -> Trace:
        assert input_view in INPUT_VIEWS, input_view
        started = time.perf_counter()
        engine, model = self.engine, self.engine.model
        suffix = build_suffix(engine.tokenizer, len(self.prefix.ids), system, cmap, question)
        controller = CONTROLLERS[system.protocol](self.prefix.chunk_spans, suffix.page_spans, engine.block_size,
                                                  reach=system.reach)
        text = _StreamText(engine.tokenizer)
        attended, steps = Counter(), Counter()
        blocks = full = input_attended = 0
        logprobs, answer_step = [], None
        stop_reason = 'max_tokens'
        try:
            prefix_len = len(self.prefix.ids)
            chunkless = _without_chunks(self.prefix, len(suffix.ids), model.device)
            for lo, hi, hidden in _input_steps(suffix, system, input_view, engine.input_chunk_tokens):
                mask = chunkless[:prefix_len + hi] if hidden else None
                logits = forward(model, list(suffix.ids[lo:hi]), self.cache, mask)
                visible_before = int(chunkless[:prefix_len + lo].sum()) if hidden else prefix_len + lo
                input_attended += (hi - lo) * visible_before + (hi - lo) * (hi - lo + 1) // 2
            while True:
                token = int(logits.argmax())
                if token in engine.stop_ids:
                    stop_reason = 'eos'
                    break
                logprobs.append(round(float(torch.log_softmax(logits.float(), dim=-1).max()), 4))
                delta = text.push(token)
                if controller is not None:
                    controller.step(delta)
                if answer_step is None and '<answer>' in text.text:
                    answer_step = len(text.ids)
                if '</answer>' in text.text:
                    stop_reason = 'answer'
                    break
                if _looping(text.text):
                    stop_reason = 'loop'
                    break
                if len(text.ids) >= engine.max_new_tokens:
                    break
                kv_len = self.cache.get_seq_length() + 1
                mask = kv_mask(controller, kv_len, model.device)
                mode = controller.mode if controller is not None else 'direct'
                attended[mode] += int(mask.sum())
                steps[mode] += 1
                blocks += kept_blocks(mask, engine.block_size)
                full += kv_len
                logits = forward(model, [token], self.cache, mask)
        finally:
            crop_to(self.cache, len(self.prefix.ids))

        events = controller.events if controller is not None else []
        match = ANSWER.search(text.text)
        return Trace(
            doc_id=self.doc.id,
            question_id=question.id,
            system=system.name,
            response=text.text,
            answer=match.group(1).strip() if match else None,
            stop_reason=stop_reason,
            n_generated=len(text.ids),
            prefix_tokens=len(self.prefix.ids),
            suffix_tokens=len(suffix.ids),
            map_tokens=suffix.map_tokens,
            attended_by_mode=dict(attended),
            steps_by_mode=dict(steps),
            attended_blocks=blocks,
            full_attention_tokens=full,
            tag_events=events,
            # the chunks a focus made visible; the tag events keep the ids the model wrote
            focused_chunks=with_neighbours(_valid_ids(events, 'focus'), system.reach, self.prefix.chunk_spans),
            routed_pages=_valid_ids(events, 'route'),
            used_global='global' in steps,
            wall_seconds=time.perf_counter() - started,
            input_attended=input_attended,
            token_logprobs=logprobs,
            answer_step=answer_step,
        )


def _without_chunks(prefix: Prefix, n_input: int, device) -> torch.Tensor:
    mask = torch.ones(len(prefix.ids) + n_input, dtype=torch.bool, device=device)
    for start, end in prefix.chunk_spans.values():
        mask[start:end] = False
    return mask


def _input_steps(suffix, system: SystemSpec, input_view: str, step_tokens: int) -> list[tuple[int, int, bool]]:
    """(start, end, chunks hidden) for each forward pass over a question's input, in order."""
    hide = system.protocol is Protocol.MAP and input_view != 'open'
    cut = suffix.question_start if hide and input_view == 'question' else len(suffix.ids)
    steps = []
    for lo, hi, hidden in ((0, cut, hide), (cut, len(suffix.ids), False)):
        steps += [(s, min(s + step_tokens, hi), hidden) for s in range(lo, hi, step_tokens)]
    return steps


LOOP_WINDOW = 160
LOOP_REPEATS = 3


def _looping(text: str) -> bool:
    # greedy decoding that repeats a passage three times has entered a cycle it will
    # not leave, so the remaining tokens would only burn GPU time
    if len(text) < LOOP_WINDOW * LOOP_REPEATS:
        return False
    return text.count(text[-LOOP_WINDOW:]) >= LOOP_REPEATS


def _valid_ids(events, tag: str) -> list[int]:
    ids = (i for e in events if e.tag == tag and not e.closing for i in e.ids if i not in e.invalid_ids)
    return list(dict.fromkeys(ids))
