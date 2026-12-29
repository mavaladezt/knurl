"""Unified Colab A100/L4 specialist LoRA trainer for Knurl language packs (TS, Go, Python, C++, Rust).

Reuses the battle-tested Knurl v1.0 training recipe:
  - Strict final or opt-in all-assistant-turn + EOS masking, zero pre-mask truncation.
  - Pre-flight batch-0 `-100` assertion before Step 1.
  - Auto-adapts to A100 (>=36 GB VRAM -> full bf16 LoRA, bs=4) or L4 (<36 GB -> QLoRA 4-bit, bs=2).
  - Exports BOTH:
      1. Hot-swappable GGUF LoRA adapter (`<MODEL_TAG>-lora.gguf`) for Knurl v2 multi-language daemon.
      2. Standalone merged GGUF (`Q4_K_M`, plus optional `Q8_0`) for Ollama / llama.cpp.
  - Writes exact SHA-256 checksums for every exported artifact into `summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

TEXT_MLP_REGEX = r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)$"
TEXT_MLP_FULL_ATTN_REGEX = (
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)$|"
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.(?:3|7|11|15|19|23|27|31)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)$"
)
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"
FORBIDDEN_PARAM_PATTERNS = ("visual", "vision", "mtp", "embed_tokens", "lm_head")


QWEN35_MLP_PER_RANK = 32 * 3 * (4096 + 12288)
# Q includes a gate. K and V each have four 256-dimensional heads.
QWEN35_ATTN_PER_RANK = 8 * ((4096 + 8192) + 2 * (4096 + 1024) + (4096 + 4096))


def compute_matched_rank_for_qwen35_9b(target_modules: str, baseline_mlp_r: int = 16) -> int:
    """Nearest uniform rank by sum of LoRA input and output dimensions."""
    if baseline_mlp_r < 1 or target_modules not in ("mlp", "mlp_full_attn"):
        raise ValueError("Expected positive rank and a text-only preset")
    per_rank = QWEN35_MLP_PER_RANK
    if target_modules == "mlp_full_attn":
        per_rank += QWEN35_ATTN_PER_RANK
    return round(QWEN35_MLP_PER_RANK * baseline_mlp_r / per_rank)


def select_target_modules(mode: str) -> str | list[str]:
    if mode == "all":
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if mode == "mlp":
        return TEXT_MLP_REGEX
    if mode == "mlp_full_attn":
        return TEXT_MLP_FULL_ATTN_REGEX
    raise ValueError(f"Unsupported --target-modules mode: {mode!r}")


def audit_trainable_lora_params(named_params, target_mode: str, expected_layers: int | None = None) -> dict[str, int]:
    """Fail closed if vision/MTP/embedding params are trainable or adapted layer count is wrong."""
    trainable = [(n, p.numel()) for n, p in named_params if getattr(p, "requires_grad", False)]
    if not trainable:
        raise AssertionError("No trainable parameters found after LoRA wrapping!")
    bad = [n for n, _ in trainable if any(tok in n.lower() for tok in FORBIDDEN_PARAM_PATTERNS)]
    if bad:
        raise AssertionError(f"Forbidden non-text-decoder trainable params detected: {bad[:5]}")
    lora_a = [n for n, _ in trainable if "lora_a" in n.lower()]
    if target_mode == "mlp" and expected_layers is not None:
        expected_projs = expected_layers * 3
        if len(lora_a) != expected_projs:
            raise AssertionError(
                f"Expected exactly {expected_projs} adapted text MLP projections ({expected_layers}x3), "
                f"found {len(lora_a)}: sample={lora_a[:4]}"
            )
    return {
        "trainable_tensors": len(trainable),
        "adapted_projections": len(lora_a),
        "trainable_params": sum(c for _, c in trainable),
    }


def _find_last_subseq(seq: list[int], sub: list[int]) -> int:
    n, m = len(seq), len(sub)
    for i in range(n - m, -1, -1):
        if seq[i : i + m] == sub:
            return i + m
    return -1


def _strip_empty_think_prefix(
    ids: list[int],
    start: int,
    stop: int,
    answer: str,
    empty_think_ids: list[int] | None,
) -> int:
    """Skip Qwen3/Qwen3.5 empty `<think>\\n\\n</think>\\n\\n` prefix so labels cover answer + EOS only."""
    if empty_think_ids and not answer.startswith("<think>"):
        end_prefix = start + len(empty_think_ids)
        if end_prefix < stop and ids[start:end_prefix] == empty_think_ids:
            return end_prefix
    return start


def _assistant_spans(ids: list[int], marker: list[int], eos_id: int) -> list[tuple[int, int]]:
    """Return half-open ChatML answer ranges including EOS but excluding headers."""
    spans = []
    for i, token in enumerate(ids):
        if token != marker[0] or ids[i:i + len(marker)] != marker:
            continue
        start = i + len(marker)
        for end in range(start, len(ids)):
            if ids[end] == eos_id:
                spans.append((start, end + 1))
                break
            if ids[end] == marker[0]:
                raise AssertionError(f"Missing assistant EOS before token {end}")
        else:
            raise AssertionError(f"Missing assistant EOS after token {i}")
    return spans


def _all_assistant_labels(ids, row, tokenizer, marker, eos_id, empty_think_ids=None):
    assistant_msgs = [m for m in row["messages"] if m["role"] == "assistant"]
    answers = [m["content"] for m in assistant_msgs]
    spans = _assistant_spans(ids, marker, eos_id)
    task = row.get("task_id")
    if not answers or len(spans) != len(answers):
        raise AssertionError(f"{task}: found {len(spans)} spans for {len(answers)} assistant turns")
    labels = [-100] * len(ids)
    supervised_turns = 0
    for turn, ((start, stop), msg) in enumerate(zip(spans, assistant_msgs), 1):
        answer = msg["content"]
        start = _strip_empty_think_prefix(ids, start, stop, answer, empty_think_ids)
        # Preserve literal tool-call tokens and whitespace. Only omit the verified EOS.
        decoded = tokenizer.decode(ids[start:stop - 1], skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        if decoded != answer:
            raise AssertionError(
                f"{task}: masking mismatch on assistant turn {turn}: "
                f"got {decoded[:80]!r} vs expected {answer[:80]!r}"
            )
        weight = msg.get("weight", 1)
        if weight is None or float(weight) > 0:
            labels[start:stop] = ids[start:stop]
            supervised_turns += 1
    if supervised_turns == 0:
        raise AssertionError(f"{task}: all assistant turns had weight <= 0")
    return labels


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_supervised_only_ce_loss(hidden_states, labels, lm_head):
    """Exact cross-entropy computed only on supervised positions (labels != -100).

    Mathematically identical to full-sequence shifted CausalLM cross_entropy, while avoiding
    materializing (B, T, vocab_size) FP32 logits (saves ~2-3.5 GB VRAM on 248K-vocab models).
    """
    import torch.nn.functional as F

    shift_hidden = hidden_states[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = shift_labels.ne(-100)
    if not mask.any():
        return (shift_hidden.sum() * 0.0)
    active_hidden = shift_hidden[mask]
    active_labels = shift_labels[mask]
    active_logits = lm_head(active_hidden).float()
    return F.cross_entropy(active_logits, active_labels)


class PadWithMaskedLabelsCollator:
    """Explicit collator that preserves exact -100 prompt masking and pads labels with -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Knurl specialist LoRA on Colab A100/L4.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--model-tag", type=str, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--supervise-all-assistant-turns", action="store_true",
                        help="Supervise every ChatML assistant answer and its EOS, including tool calls.")
    parser.add_argument("--max-seq-length", type=int, default=4096,
                        help="Full chat token limit, e.g. 8192 or 16384. Overlong chats are dropped.")
    parser.add_argument("--resume-lora-dir", type=Path,
                        help="Continue training a PEFT adapter with a fresh optimizer and schedule.")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--target-modules",
        choices=("all", "mlp", "mlp_full_attn"),
        default="all",
        help="LoRA target preset: 'all' (q/k/v/o/gate/up/down), 'mlp' (text-decoder MLP only), 'mlp_full_attn'.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Apply enable_thinking=False for Qwen3/Qwen3.5 and mask empty <think> prefix to match --reasoning off.",
    )
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional hard step cap (e.g. 5 for smoke tests)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=60)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--no-load-best", action="store_true", help="Keep final checkpoint without load_best_model_at_end")
    parser.add_argument("--export-all-checkpoints", action="store_true", help="Export every saved step checkpoint as a FP16 GGUF LoRA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-q8", action="store_true")
    parser.add_argument(
        "--lora-only",
        action="store_true",
        help="Export hot-swappable FP16 GGUF LoRA + trainable PEFT tar.gz only (skip 28GB CPU merge & Q4_K_M quantize)",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Force 4-bit QLoRA regardless of VRAM")
    parser.add_argument("--force-bf16", action="store_true", help="Force true BF16 base weights (no silent 4-bit fallback)")
    parser.add_argument("--use-hf-peft", action="store_true", help="Load directly via HF Transformers + PEFT instead of Unsloth")
    parser.add_argument("--batch-size", type=int, default=0, help="Override per-device microbatch size")
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    parser.add_argument("--match-mlp-r16-budget", action="store_true",
                        help="Match Qwen3.5-9B MLP r16 with equal rank and alpha")
    args = parser.parse_args()
    if args.match_mlp_r16_budget:
        if args.target_modules == "all" or args.resume_lora_dir:
            parser.error("Budget matching requires a fresh mlp or mlp_full_attn adapter")
        args.lora_alpha = args.lora_r = compute_matched_rank_for_qwen35_9b(args.target_modules)

    if args.max_seq_length <= 0:
        parser.error("--max-seq-length must be positive")
    if args.load_in_4bit and args.force_bf16:
        parser.error("Cannot combine --load-in-4bit with --force-bf16")
    if args.resume_lora_dir and not (args.resume_lora_dir / "adapter_config.json").is_file():
        parser.error("--resume-lora-dir must contain adapter_config.json")

    if not args.use_hf_peft:
        import unsloth  # noqa: F401 — must be imported before transformers/peft
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    if not args.use_hf_peft:
        from unsloth import FastLanguageModel

    out_lora = Path(f"/content/checkpoints/{args.model_tag}-lora")
    merged_final = Path(f"/content/merged_{args.model_tag}")
    gguf_dir = Path("/content/gguf")
    out_lora.mkdir(parents=True, exist_ok=True)
    gguf_dir.mkdir(parents=True, exist_ok=True)

    # Pre-flight toolchain check BEFORE loading model / burning GPU minutes
    conv_lora = args.llama_cpp_dir / "convert_lora_to_gguf.py"
    conv_hf = args.llama_cpp_dir / "convert_hf_to_gguf.py"
    quant_bin = args.llama_cpp_dir / "build" / "bin" / "llama-quantize"
    reqs = (conv_lora,) if args.lora_only else (conv_lora, conv_hf, quant_bin)
    for req in reqs:
        if not req.exists():
            raise FileNotFoundError(f"Required llama.cpp export tool missing before training: {req}")

    t0 = time.perf_counter()
    with open(args.train_jsonl, "r", encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    with open(args.val_jsonl, "r", encoding="utf-8") as f:
        val_rows = [json.loads(line) for line in f if line.strip()]

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    is_14b = any(tag in args.base_model.lower() for tag in ("14b", "24b", "27b"))
    if args.force_bf16:
        if vram_gb < 22:
            raise RuntimeError(f"--force-bf16 requested on {vram_gb:.1f}GB GPU (need >=22GB VRAM)")
        load_4bit = False
    else:
        load_4bit = args.load_in_4bit or (vram_gb < 36) or (is_14b and args.max_seq_length > 4096 and vram_gb < 70)
    if args.batch_size > 0:
        per_dev_bs = args.batch_size
    elif is_14b and args.max_seq_length > 4096:
        per_dev_bs = 1
    else:
        per_dev_bs = 4 if vram_gb >= 36 else 2
        token_budget = per_dev_bs * 4096
        while per_dev_bs > 1 and per_dev_bs * args.max_seq_length > token_budget:
            per_dev_bs //= 2
    grad_accum = max(1, 16 // per_dev_bs)
    targets = select_target_modules(args.target_modules)
    print(
        f"[{args.model_tag}] Loaded raw train={len(train_rows)}, val={len(val_rows)} | "
        f"VRAM={vram_gb:.1f}GB load_4bit={load_4bit} use_hf_peft={args.use_hf_peft} "
        f"targets={args.target_modules} r={args.lora_r} alpha={args.lora_alpha} bs={per_dev_bs}x{grad_accum}",
        flush=True,
    )

    hf_cfg = AutoConfig.from_pretrained(args.base_model)
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    expected_layers = getattr(text_cfg, "num_hidden_layers", None)

    if args.use_hf_peft:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        archs = getattr(hf_cfg, "architectures", None) or []
        from transformers import PreTrainedModel
        if hasattr(PreTrainedModel, "set_use_kernels"):
            load_kwargs["use_kernels"] = False
        if any("ConditionalGeneration" in a for a in archs):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(args.base_model, **load_kwargs)
            # Offload unused vision encoder to CPU during text-only bf16 SFT (~1.4 GB VRAM saved).
            # Guard with `not load_4bit` because bitsandbytes Linear4bit layers cannot move to CPU via .to().
            if not load_4bit and args.target_modules in ("mlp", "mlp_full_attn"):
                inner = getattr(model, "model", model)
                if hasattr(inner, "visual") and inner.visual is not None:
                    inner.visual.to("cpu")
                    torch.cuda.empty_cache()
        else:
            model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
        model.config.use_cache = False
        if args.resume_lora_dir:
            model = PeftModel.from_pretrained(model, str(args.resume_lora_dir), is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.base_model,
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16 if args.force_bf16 else None,
            load_in_4bit=load_4bit,
        )
        model.config.use_cache = False
        if args.resume_lora_dir:
            model = PeftModel.from_pretrained(model, str(args.resume_lora_dir), is_trainable=True)
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
        else:
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=targets,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )

    param_audit = audit_trainable_lora_params(model.named_parameters(), args.target_modules, expected_layers)
    if args.match_mlp_r16_budget:
        budget_params = 16 * QWEN35_MLP_PER_RANK
        if abs(param_audit["trainable_params"] / budget_params - 1) > 0.08:
            raise ValueError(f"Outside Qwen3.5-9B MLP r16 parameter budget: {param_audit}")
    print(f"[{args.model_tag}] Trainable LoRA audit PASSED: {param_audit}", flush=True)

    assistant_marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    empty_think_ids = tokenizer.encode(EMPTY_THINK_PREFIX, add_special_tokens=False) if args.disable_thinking else None
    template_kwargs = {"enable_thinking": False} if args.disable_thinking else {}
    eos_id = tokenizer.eos_token_id
    if args.supervise_all_assistant_turns:
        if (tokenizer.encode("<|im_end|>", add_special_tokens=False) != [eos_id]
                or tokenizer.encode("<|im_start|>", add_special_tokens=False) != assistant_marker[:1]):
            raise ValueError("Expected ChatML start token and <|im_end|> EOS")

    def build_strict_masked_dataset(rows: list[dict], split_name: str) -> Dataset:
        kept = []
        dropped_overlong = 0
        for row in rows:
            if not args.supervise_all_assistant_turns:
                expected_answer = row["messages"][-1]["content"]
                assert row["messages"][-1]["role"] == "assistant"
            text = tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False, **template_kwargs
            )
            full_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(full_ids) > args.max_seq_length:
                dropped_overlong += 1
                continue
            if args.supervise_all_assistant_turns:
                labels = _all_assistant_labels(
                    full_ids, row, tokenizer, assistant_marker, eos_id, empty_think_ids=empty_think_ids
                )
                kept.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels})
                continue
            if args.disable_thinking:
                prompt_text = tokenizer.apply_chat_template(
                    row["messages"][:-1], tokenize=False, add_generation_prompt=True, **template_kwargs
                )
                assert text.startswith(prompt_text), (
                    f"Inference-prefix parity mismatch on {row.get('task_id')}: "
                    f"prompt tail={prompt_text[-60:]!r} vs full={text[len(prompt_text)-60:len(prompt_text)+40]!r}"
                )
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                assert full_ids[:len(prompt_ids)] == prompt_ids, (
                    f"Token boundary drift between prompt and full chat on {row.get('task_id')}"
                )
                start = len(prompt_ids)
            else:
                start = _find_last_subseq(full_ids, assistant_marker)
            assert start != -1 and start < len(full_ids), f"Missing assistant marker in {row.get('task_id')}"
            supervised_ids = full_ids[start:]
            decoded_sup = tokenizer.decode(supervised_ids, skip_special_tokens=True).strip()
            assert decoded_sup == expected_answer.strip(), (
                f"Masking mismatch on {row.get('task_id')}: got {decoded_sup[:80]!r} "
                f"vs expected {expected_answer.strip()[:80]!r}"
            )
            assert eos_id in supervised_ids[-3:], f"Missing EOS in supervised tail of {row.get('task_id')}"
            labels = [-100] * start + supervised_ids
            kept.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels})
        scope = "all_assistant_turns" if args.supervise_all_assistant_turns else "final_turn"
        print(
            f"[{args.model_tag}] {split_name}: kept={len(kept)}, "
            f"dropped_overlong(>{args.max_seq_length})={dropped_overlong}, verified_100%_exact_{scope}=True",
            flush=True,
        )
        return Dataset.from_list(kept)

    train_ds = build_strict_masked_dataset(train_rows, "train")
    val_ds = build_strict_masked_dataset(val_rows, "val")

    collator = PadWithMaskedLabelsCollator(pad_token_id=tokenizer.pad_token_id)
    sample_batch = collator([train_ds[0], train_ds[1]])
    for idx in range(2):
        orig_len = len(train_ds[idx]["input_ids"])
        orig_sup = sum(1 for x in train_ds[idx]["labels"] if x != -100)
        bat_lbl = sample_batch["labels"][idx].tolist()
        bat_sup = sum(1 for x in bat_lbl if x != -100)
        assert bat_sup == orig_sup, f"Collator corrupted labels: {bat_sup} != {orig_sup}"
        assert all(x == -100 for x in bat_lbl[orig_len:]), "Padding not masked with -100!"
    print(f"[{args.model_tag}] Pre-flight collator check PASSED", flush=True)

    load_best = (args.max_steps < 0) and (not args.no_load_best)
    train_kwargs = dict(
        output_dir=f"/content/runs/{args.model_tag}_tmp",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=per_dev_bs,
        per_device_eval_batch_size=min(2, per_dev_bs),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps if args.max_steps < 0 else min(2, args.max_steps),
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        optim="adamw_8bit" if not args.use_hf_peft else "adamw_bnb_8bit",
        weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10 if args.max_steps < 0 else 1,
        eval_strategy="no" if args.max_steps > 0 else "steps",
        eval_steps=args.eval_steps,
        save_strategy="no" if args.max_steps > 0 else "steps",
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=load_best,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        prediction_loss_only=True,
    )
    if load_best:
        train_kwargs["metric_for_best_model"] = "eval_loss"
        train_kwargs["greater_is_better"] = False
    train_args = TrainingArguments(**train_kwargs)

    class _MemoryEfficientTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs or not args.use_hf_peft:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            lm_head = base.get_output_embeddings()
            backbone = getattr(base, "model", None)
            if backbone is not None and hasattr(backbone, "language_model"):
                backbone = backbone.language_model
            if lm_head is None or backbone is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            labels = inputs["labels"]
            out = backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
            return compute_supervised_only_ce_loss(out.last_hidden_state, labels, lm_head)

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            if not args.use_hf_peft:
                return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                with self.compute_loss_context_manager():
                    loss = self.compute_loss(model, inputs, return_outputs=False)
                loss = loss.detach().mean()
            return (loss, None, None)

    trainer = _MemoryEfficientTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print(f"[{args.model_tag}] Starting SFT ({args.epochs} epochs, lr={args.lr}) ...", flush=True)
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    print(f"[{args.model_tag}] Train: {train_result.metrics}", flush=True)
    print(f"[{args.model_tag}] Eval:  {eval_metrics}", flush=True)

    model.save_pretrained(str(out_lora))
    tokenizer.save_pretrained(str(out_lora))
    lora_tgz = Path(f"/content/checkpoints/{args.model_tag}-lora.tar.gz")
    if hasattr(os, "sync"):
        os.sync()
    tar_res = subprocess.run(
        ["tar", "--warning=no-file-changed", "-czf", str(lora_tgz), "-C", "/content/checkpoints", f"{args.model_tag}-lora"],
    )
    if tar_res.returncode not in (0, 1) or not lora_tgz.exists() or lora_tgz.stat().st_size == 0:
        raise RuntimeError(f"tar failed (rc={tar_res.returncode}) creating {lora_tgz}")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    ggufs: dict[str, str] = {}

    # 1. Export hot-swappable GGUF LoRA adapter (required for Knurl v2 multi-language daemon)
    # Prefer the already-cached local HF snapshot via --base so conversion is 100% offline and immune to HF CDN 504s.
    local_base_dir = None
    try:
        from huggingface_hub import snapshot_download
        local_base_dir = snapshot_download(args.base_model, local_files_only=True)
    except Exception:
        local_base_dir = None

    def _export_lora_gguf(adapter_dir: Path, out_gguf: Path) -> None:
        base_flag = ["--base", str(local_base_dir)] if local_base_dir else ["--base-model-id", args.base_model]
        cmd = [
            "python3",
            str(conv_lora),
            str(adapter_dir),
            *base_flag,
            "--outfile",
            str(out_gguf),
            "--outtype",
            "f16",
        ]
        for attempt in range(1, 5):
            try:
                subprocess.run(cmd, check=True)
                return
            except subprocess.CalledProcessError:
                if attempt == 4:
                    raise
                print(f"[{args.model_tag}] GGUF export attempt {attempt} failed; retrying in {attempt * 5}s...", flush=True)
                time.sleep(attempt * 5)

    lora_gguf = gguf_dir / f"{args.model_tag}-lora.gguf"
    print(f"[{args.model_tag}] Exporting hot-swappable GGUF LoRA -> {lora_gguf} (base={'local' if local_base_dir else 'remote'}) ...", flush=True)
    _export_lora_gguf(out_lora, lora_gguf)
    assert lora_gguf.exists() and lora_gguf.stat().st_size > 0, f"Missing GGUF LoRA: {lora_gguf}"
    if args.match_mlp_r16_budget and abs(lora_gguf.stat().st_size / (2 * budget_params) - 1) > 0.08:
        raise ValueError("Exported FP16 GGUF outside MLP r16 size budget")
    ggufs[lora_gguf.name] = _sha256(lora_gguf)

    if args.export_all_checkpoints:
        run_tmp = Path(f"/content/runs/{args.model_tag}_tmp")
        ckpts = sorted(
            [p for p in run_tmp.glob("checkpoint-*") if (p / "adapter_config.json").is_file()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
        )
        for ckpt in ckpts:
            step = ckpt.name.split("-")[-1]
            step_gguf = gguf_dir / f"{args.model_tag}-step{step}-lora.gguf"
            print(f"[{args.model_tag}] Exporting step-{step} GGUF LoRA -> {step_gguf} ...", flush=True)
            _export_lora_gguf(ckpt, step_gguf)
            assert step_gguf.exists() and step_gguf.stat().st_size > 0
            ggufs[step_gguf.name] = _sha256(step_gguf)

    # 2. Merge LoRA on CPU RAM -> standalone GGUF Q4_K_M (+ optional Q8_0)
    if not args.lora_only:
        print(f"[{args.model_tag}] Merging LoRA on CPU RAM -> GGUF Q4_K_M ...", flush=True)
        base_m = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        tok = AutoTokenizer.from_pretrained(str(out_lora))
        merged = PeftModel.from_pretrained(base_m, str(out_lora)).merge_and_unload()
        merged.save_pretrained(str(merged_final), safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(str(merged_final))
        del merged, base_m
        gc.collect()

        f16_path = gguf_dir / f"{args.model_tag}-f16.gguf"
        q4_path = gguf_dir / f"{args.model_tag}-Q4_K_M.gguf"
        subprocess.run(
            [
                "python3",
                str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
                str(merged_final),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        subprocess.run(
            [str(quant_bin), str(f16_path), str(q4_path), "Q4_K_M"],
            check=True,
        )
        assert q4_path.exists() and q4_path.stat().st_size > 0, f"Missing Q4 GGUF: {q4_path}"
        ggufs[q4_path.name] = _sha256(q4_path)

        if args.export_q8:
            q8_path = gguf_dir / f"{args.model_tag}-Q8_0.gguf"
            subprocess.run(
                [str(quant_bin), str(f16_path), str(q8_path), "Q8_0"],
                check=True,
            )
            assert q8_path.exists() and q8_path.stat().st_size > 0, f"Missing Q8 GGUF: {q8_path}"
            ggufs[q8_path.name] = _sha256(q8_path)

        f16_path.unlink(missing_ok=True)
        shutil.rmtree(merged_final, ignore_errors=True)

    summary = {
        "model_tag": args.model_tag,
        "supervise_all_assistant_turns": args.supervise_all_assistant_turns,
        "base_model": args.base_model,
        "resume_lora_dir": str(args.resume_lora_dir) if args.resume_lora_dir else None,
        "max_seq_length": args.max_seq_length,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "lora_tar_sha256": _sha256(lora_tgz),
        "ggufs": ggufs,
    }
    (out_lora / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.model_tag}] ALL DONE in {summary['elapsed_min']} min -> {list(ggufs.keys())}", flush=True)


if __name__ == "__main__":
    main()
