"""Unit tests for Qwen3.5 / Qwen3 LoRA target isolation and T0 thinking-prefix masking."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from training.train_specialist_lora import (
    EMPTY_THINK_PREFIX,
    TEXT_MLP_FULL_ATTN_REGEX,
    TEXT_MLP_REGEX,
    _all_assistant_labels,
    audit_trainable_lora_params,
    select_target_modules,
)


class _FakeTokenizer:
    """Byte-level tokenizer mimicking ChatML + Qwen3/Qwen3.5 <think> tokens."""

    def __init__(self) -> None:
        self.eos_token_id = 999
        self._special = {"<|im_start|>": 998, "<|im_end|>": 999}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        rev = {998: "<|im_start|>", 999: "<|im_end|>"}
        parts = []
        for tid in ids:
            if tid in rev:
                if not skip_special_tokens:
                    parts.append(rev[tid])
            else:
                parts.append(chr(tid))
        return "".join(parts)


def test_mlp_regex_isolates_qwen35_text_decoder_only():
    pat = re.compile(select_target_modules("mlp"))
    # Text decoder MLP layers (32 layers x 3 = 96)
    qwen35_names = [
        f"model.language_model.layers.{i}.mlp.{p}"
        for i in range(32)
        for p in ("gate_proj", "up_proj", "down_proj")
    ]
    # Vision, MTP, linear_attn, self_attn, embed, lm_head must NOT match!
    forbidden = [
        "model.visual.blocks.0.mlp.gate_proj",
        "model.visual.blocks.0.mlp.up_proj",
        "model.visual.merger.mlp.0",
        "mtp.layers.0.mlp.gate_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.embed_tokens",
        "lm_head",
    ]
    matched = [n for n in qwen35_names + forbidden if pat.search(n)]
    assert matched == qwen35_names
    assert len(matched) == 96

    # Also matches Qwen3-14B (40 layers x 3 = 120)
    qwen3_names = [
        f"model.layers.{i}.mlp.{p}"
        for i in range(40)
        for p in ("gate_proj", "up_proj", "down_proj")
    ]
    assert len([n for n in qwen3_names if pat.search(n)]) == 120


def test_mlp_full_attn_regex_hits_exact_128_qwen35_projections():
    pat = re.compile(TEXT_MLP_FULL_ATTN_REGEX)
    all_layers = []
    for i in range(32):
        for p in ("gate_proj", "up_proj", "down_proj"):
            all_layers.append(f"model.language_model.layers.{i}.mlp.{p}")
        if i in (3, 7, 11, 15, 19, 23, 27, 31):
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                all_layers.append(f"model.language_model.layers.{i}.self_attn.{p}")
        else:
            all_layers.append(f"model.language_model.layers.{i}.linear_attn.out_proj")
    matched = [n for n in all_layers if pat.search(n)]
    assert len(matched) == 96 + 8 * 4


def test_audit_trainable_lora_params_fail_closed():
    fake_p = lambda n=10: SimpleNamespace(requires_grad=True, numel=lambda: n)
    good = [
        (f"base_model.model.model.language_model.layers.{i}.mlp.{p}.lora_A.default.weight", fake_p())
        for i in range(32)
        for p in ("gate_proj", "up_proj", "down_proj")
    ]
    res = audit_trainable_lora_params(good, "mlp", expected_layers=32)
    assert res["adapted_projections"] == 96

    with pytest.raises(AssertionError, match="Forbidden"):
        audit_trainable_lora_params(good + [("base_model.model.model.visual.blocks.0.mlp.gate_proj.lora_A.weight", fake_p())], "mlp", 32)

    with pytest.raises(AssertionError, match="Expected exactly 96"):
        audit_trainable_lora_params(good[:-1], "mlp", 32)


def test_all_assistant_labels_strips_empty_think_and_respects_weight_zero():
    tok = _FakeTokenizer()
    marker = tok.encode("<|im_start|>assistant\n")
    empty_think_ids = tok.encode(EMPTY_THINK_PREFIX)
    # Multi-turn Qwen3/Qwen3.5 rendering: earlier turn has no <think>, final turn has empty <think>\n\n</think>\n\n
    chat = (
        "<|im_start|>user\nFix it<|im_end|>\n"
        "<|im_start|>assistant\nbad_attempt()<|im_end|>\n"
        "<|im_start|>user\nError: fail<|im_end|>\n"
        f"<|im_start|>assistant\n{EMPTY_THINK_PREFIX}good_fix()<|im_end|>\n"
    )
    ids = tok.encode(chat)
    row = {
        "task_id": "t1",
        "messages": [
            {"role": "user", "content": "Fix it"},
            {"role": "assistant", "content": "bad_attempt()", "weight": 0},
            {"role": "user", "content": "Error: fail"},
            {"role": "assistant", "content": "good_fix()", "weight": 1},
        ],
    }
    labels = _all_assistant_labels(ids, row, tok, marker, tok.eos_token_id, empty_think_ids=empty_think_ids)
    supervised = [tid for tid in labels if tid != -100]
    assert tok.decode(supervised, skip_special_tokens=False) == "good_fix()<|im_end|>"
