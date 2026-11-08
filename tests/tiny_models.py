from __future__ import annotations

import functools
import random

import torch
from transformers import (
    AutoTokenizer,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

from hilda.types import Document, Question

SMOL = 'HuggingFaceTB/SmolLM2-135M-Instruct'
GEMMA4 = 'google/gemma-4-E2B-it'
SLIDING_WINDOW = 8


@functools.cache
def tokenizer(name: str):
    return AutoTokenizer.from_pretrained(name)


def tiny_llama(vocab: int):
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    )).eval()


def tiny_gemma3(vocab: int):
    torch.manual_seed(0)
    return Gemma3ForCausalLM(Gemma3TextConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=SLIDING_WINDOW,
        layer_types=['sliding_attention', 'full_attention'] * 2,
    )).eval()


def tiny_gemma4(vocab: int):
    # the real checkpoints' shape in miniature: mostly sliding layers, wider full-attention
    # layers with shared keys and values, and trailing layers that reuse earlier KV
    torch.manual_seed(0)
    return Gemma4ForCausalLM(Gemma4TextConfig(
        vocab_size=vocab, vocab_size_per_layer_input=vocab, hidden_size=32, intermediate_size=64,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        global_head_dim=16, num_global_key_value_heads=1, attention_k_eq_v=True,
        hidden_size_per_layer_input=4, sliding_window=SLIDING_WINDOW, num_kv_shared_layers=2,
        layer_types=['sliding_attention', 'sliding_attention', 'full_attention'] * 2,
    )).eval()


TINY_MODELS = {'llama': tiny_llama, 'gemma3': tiny_gemma3, 'gemma4': tiny_gemma4}

WORDS = ('harbor reactor ledger quartet nebula vaccine tariff glacier orchard turbine '
         'archive canal furnace meadow signal pigment compass lantern').split()
NAMES = ('Marta Quell', 'Ivo Brandt', 'Selene Okafor', 'Tomas Reyes', 'Ada Lindqvist', 'Ravi Osei')


def make_document(n_paragraphs: int = 24, seed: int = 0) -> Document:
    rng = random.Random(seed)
    paragraphs = []
    for i in range(n_paragraphs):
        name = NAMES[i % len(NAMES)]
        body = ' '.join(rng.choice(WORDS) for _ in range(30))
        paragraphs.append(f'Section {i}. {name} studied the {WORDS[i % len(WORDS)]}. {body}.')
    text = '\n\n'.join(paragraphs)
    target = text.index('Section 1.')
    questions = (
        Question('q1', 'Who studied the reactor?', ('Ivo Brandt',), 'short', ((target, target + 40),)),
        Question('q2', 'What did Tomas Reyes study?', ('quartet',), 'short'),
    )
    return Document('doc0', 'Toy document', text, questions, 'synthetic', {'bucket': 'toy'})
