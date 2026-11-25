from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from hilda.controller import CONTROLLERS, Controller
from hilda.prompt import Prefix, build_prefix, build_suffix
from hilda.types import Chunk, ContextMap, Document, Protocol, Question, SystemSpec, Trace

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
    def answer(self, question: Question, system: SystemSpec, cmap: ContextMap | None,
               hide_chunks_from_input: bool = False) -> Trace:
        # with hide_chunks_from_input a map system reads its instructions, map and question
        # without seeing the document, so the model learns chunk content only by opening chunks
        started = time.perf_counter()
        engine, model = self.engine, self.engine.model
        suffix = build_suffix(engine.tokenizer, len(self.prefix.ids), system, cmap, question)
        controller = CONTROLLERS[system.protocol](self.prefix.chunk_spans, suffix.page_spans, engine.block_size)
        text = _StreamText(engine.tokenizer)
        attended, steps = Counter(), Counter()
        blocks = full = 0
        stop_reason = 'max_tokens'
        try:
            input_mask = None
            if hide_chunks_from_input and system.protocol is Protocol.MAP:
                input_mask = _without_chunks(self.prefix, len(suffix.ids), model.device)
            for start in range(0, len(suffix.ids), engine.input_chunk_tokens):
                part = list(suffix.ids[start:start + engine.input_chunk_tokens])
                seen = self.cache.get_seq_length() + len(part)
                logits = forward(model, part, self.cache, None if input_mask is None else input_mask[:seen])
            while True:
                token = int(logits.argmax())
                if token in engine.stop_ids:
                    stop_reason = 'eos'
                    break
                delta = text.push(token)
                if controller is not None:
                    controller.step(delta)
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
            focused_chunks=_valid_ids(events, 'focus'),
            routed_pages=_valid_ids(events, 'route'),
            used_global='global' in steps,
            wall_seconds=time.perf_counter() - started,
            input_attended=_input_attended(self.prefix, len(suffix.ids), input_mask),
        )


def _without_chunks(prefix: Prefix, n_input: int, device) -> torch.Tensor:
    mask = torch.ones(len(prefix.ids) + n_input, dtype=torch.bool, device=device)
    for start, end in prefix.chunk_spans.values():
        mask[start:end] = False
    return mask


def _input_attended(prefix: Prefix, n_input: int, mask: torch.Tensor | None) -> int:
    # each input token reads the visible part of the prefix plus the input tokens before it
    visible = len(prefix.ids) if mask is None else int(mask[:len(prefix.ids)].sum())
    return n_input * visible + n_input * (n_input + 1) // 2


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
