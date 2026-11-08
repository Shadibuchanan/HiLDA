"""Masking proof and resource profile on a real checkpoint.

Writes one JSON with (a) whether corrupting cached keys and values at positions the
DA mask hides changes the next-token logits, and (b) prefill time, per-token decode
time and peak GPU memory at each context length.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from hilda.chunking import chunk_document
from hilda.controller import CONTROLLERS
from hilda.data.synthetic import make_document, offline_filler
from hilda.engine import forward, kv_mask, new_cache, prefill
from hilda.prompt import build_prefix
from hilda.run import attention_layout, load_model
from hilda.types import Protocol


def corrupt(cache, hidden: torch.Tensor) -> int:
    gen = torch.Generator(device=hidden.device).manual_seed(1)
    touched = 0
    for layer in cache.layers:
        if not layer.is_initialized:
            continue
        seq, held = layer.get_seq_length(), layer.keys.shape[-2]
        idx = hidden[seq - held:seq].nonzero().squeeze(1)
        for states in {id(layer.keys): layer.keys, id(layer.values): layer.values}.values():
            noise = torch.randn(states[..., idx, :].shape, generator=gen, device=states.device, dtype=states.dtype)
            states[..., idx, :] = noise * 10
        touched += idx.numel()
    return touched


def document_prefix(tokenizer, target_tokens: int):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    doc = make_document(0, target_tokens, 8, offline_filler(max(50, target_tokens // 100)), lambda t: len(encode(t)))
    return build_prefix(tokenizer, chunk_document(doc, encode))


@torch.inference_mode()
def masking_check(model, tokenizer, target_tokens: int) -> dict:
    prefix = document_prefix(tokenizer, target_tokens)
    clean = new_cache(model)
    prefill(model, list(prefix.ids), clean)

    controller = CONTROLLERS[Protocol.DA](prefix.chunk_spans, {}, 16)
    controller.step('<focus magic_chunks="2">')
    kv_len = len(prefix.ids) + 1
    mask = kv_mask(controller, kv_len, model.device)
    full = kv_mask(None, kv_len, model.device)

    corrupted = copy.deepcopy(clean)
    touched = corrupt(corrupted, ~mask)
    token = [tokenizer.encode(' The', add_special_tokens=False)[0]]
    masked_clean = forward(model, token, copy.deepcopy(clean), mask).float()
    masked_corrupt = forward(model, token, copy.deepcopy(corrupted), mask).float()
    open_clean = forward(model, token, copy.deepcopy(clean), full).float()
    open_corrupt = forward(model, token, copy.deepcopy(corrupted), full).float()
    return {
        'prefix_tokens': len(prefix.ids),
        'hidden_tokens': int((~mask).sum()),
        'cache_entries_corrupted': touched,
        'masked_max_abs_diff': float((masked_corrupt - masked_clean).abs().max()),
        'masked_same_argmax': bool(masked_corrupt.argmax() == masked_clean.argmax()),
        'unmasked_max_abs_diff': float((open_corrupt - open_clean).abs().max()),
    }


@torch.inference_mode()
def profile(model, tokenizer, target_tokens: int, decode_steps: int = 32) -> dict:
    prefix = document_prefix(tokenizer, target_tokens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cache = new_cache(model)
    started = time.perf_counter()
    logits = prefill(model, list(prefix.ids), cache)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - started

    controller = CONTROLLERS[Protocol.DA](prefix.chunk_spans, {}, 16)
    started = time.perf_counter()
    for _ in range(decode_steps):
        token = int(logits.argmax())
        logits = forward(model, [token], cache, kv_mask(controller, cache.get_seq_length() + 1, model.device))
    torch.cuda.synchronize()
    return {
        'target_tokens': target_tokens,
        'prefix_tokens': len(prefix.ids),
        'prefill_seconds': prefill_s,
        'decode_ms_per_token': 1000 * (time.perf_counter() - started) / decode_steps,
        'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--lengths', default='16000,32000,64000')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    model, tokenizer = load_model(args.model)
    result = {
        'model': args.model,
        'gpu': torch.cuda.get_device_name(),
        'weights_gib': torch.cuda.memory_allocated() / 2**30,
        **attention_layout(model),
        'masking': masking_check(model, tokenizer, 8000),
        'profile': [],
    }
    print(json.dumps(result['masking']), flush=True)
    for n in (int(x) for x in args.lengths.split(',')):
        result['profile'].append(profile(model, tokenizer, n))
        print(json.dumps(result['profile'][-1]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
