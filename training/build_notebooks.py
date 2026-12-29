"""Generator for Knurl's Colab SFT and GRPO Jupyter notebooks.

Keeps notebook cells cleanly formatted, syntax-checked, and reproducible.
Run `uv run python training/build_notebooks.py` to regenerate `.ipynb` files.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent


def _md(text: str) -> dict[str, Any]:
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def _code(text: str) -> dict[str, Any]:
    src = text.strip("\n")
    # Syntax-check non-magic Python cells at build time
    if not src.lstrip().startswith("%%"):
        py_lines = []
        for ln in src.splitlines():
            stripped = ln.lstrip()
            if stripped.startswith("!") or stripped.startswith("%"):
                indent = ln[: len(ln) - len(stripped)]
                py_lines.append(f"{indent}pass")
            else:
                py_lines.append(ln)
        ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def _notebook(cells: list[dict[str, Any]], gpu_note: str = "A100") -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": gpu_note,
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_sft_notebook() -> dict[str, Any]:
    cells = [
        _md(
            """# Knurl Phase 1 — Stage A: SFT Warmup LoRA (`Qwen2.5-Coder-7B-Instruct`)

Trains a lightweight LoRA warmup adapter on **3,036 compiler/test/clippy-verified Rust repair tasks** (`sft_train.jsonl`, 160 held-out `sft_val.jsonl`, zero overlap with locked `eval_rust_v2.jsonl`).

**Why SFT warmup before GRPO?**
- Locks strict output formatting (single fenced ```` ```rust ... ``` ```` block, zero chatter, zero `#[cfg(test)]` tampering) so GRPO spends GPU compute learning hard Rust semantics rather than output syntax.
- Takes **~20–30 minutes** on a Colab A100 (~2–5 Compute Units).

**Before running:**
1. Runtime -> Change runtime type -> **A100 GPU** (also works on L4 with 4-bit auto-fallback).
2. Upload `knurl_colab_bundle.tar.gz` to `MyDrive/knurl/knurl_colab_bundle.tar.gz` in Google Drive.
3. Run all cells. The trained LoRA (~300 MB) saves to `MyDrive/knurl/checkpoints/knurl-rust-7b-sft-lora`."""
        ),
        _code(
            """# === CONFIGURATION (edit here only) ===
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"  # Phase 1B switch: "Qwen/Qwen2.5-Coder-14B-Instruct"
DRIVE_WORKDIR = "/content/drive/MyDrive/knurl"
BUNDLE_PATH = f"{DRIVE_WORKDIR}/knurl_colab_bundle.tar.gz"
OUTPUT_NAME = "knurl-rust-7b-sft-lora"

# LoRA & Training hyperparameters
LORA_R = 32
LORA_ALPHA = 64
MAX_SEQ_LENGTH = 3072
NUM_EPOCHS = 2
LEARNING_RATE = 2e-4
PER_DEVICE_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # effective batch size = 16
WARMUP_RATIO = 0.05
SEED = 42
# None = auto (bf16 full LoRA on >=36GB VRAM for 7B; 4-bit QLoRA on smaller GPUs or 14B)
LOAD_IN_4BIT = None
"""
        ),
        _md("## 1. Check GPU & Mount Google Drive"),
        _code(
            """import os
import torch
from google.colab import drive

assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Runtime -> A100 or L4."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | CPUs: {os.cpu_count()}")

if LOAD_IN_4BIT is None:
    is_14b = "14b" in BASE_MODEL.lower()
    LOAD_IN_4BIT = True if (vram_gb < 36 or (is_14b and vram_gb < 70)) else False
print(f"Selected mode: {'4-bit QLoRA' if LOAD_IN_4BIT else 'bf16 LoRA'}")

drive.mount("/content/drive")
os.makedirs(f"{DRIVE_WORKDIR}/checkpoints", exist_ok=True)
assert os.path.exists(BUNDLE_PATH), f"Bundle not found at {BUNDLE_PATH}. Upload knurl_colab_bundle.tar.gz first."
print(f"Found bundle: {BUNDLE_PATH} ({os.path.getsize(BUNDLE_PATH)/1e6:.2f} MB)")
"""
        ),
        _md("## 2. Install Unsloth & Dependencies + Unpack Knurl Bundle"),
        _code(
            """!pip install -q --upgrade --no-cache-dir unsloth trl peft accelerate datasets pyyaml
!rm -rf /content/knurl && mkdir -p /content
!tar -xzf "{BUNDLE_PATH}" -C /content
!ls -la /content/knurl /content/knurl/data
"""
        ),
        _md("## 3. Load SFT Dataset & Verify Formatting"),
        _code(
            """import json
from collections import Counter
from datasets import Dataset

SFT_TRAIN_PATH = "/content/knurl/data/sft_train.jsonl"
SFT_VAL_PATH = "/content/knurl/data/sft_val.jsonl"

def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

train_rows = load_jsonl(SFT_TRAIN_PATH)
val_rows = load_jsonl(SFT_VAL_PATH)

print(f"Loaded SFT train={len(train_rows)}, val={len(val_rows)}")
print("Train categories:", dict(sorted(Counter(r["category"] for r in train_rows).items())))
print("Max est tokens (train):", max(r["est_total_tokens"] for r in train_rows))

train_ds = Dataset.from_list(train_rows)
val_ds = Dataset.from_list(val_rows)
"""
        ),
        _md("## 4. Load Model & Attach LoRA Adapter"),
        _code(
            """from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=LOAD_IN_4BIT,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0.0,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)

def apply_chat_template(batch):
    texts = [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for msgs in batch["messages"]
    ]
    return {"text": texts}

train_ds = train_ds.map(apply_chat_template, batched=True)
val_ds = val_ds.map(apply_chat_template, batched=True)
print("--- Sample formatted example (first 600 chars) ---")
print(train_ds[0]["text"][:600])
"""
        ),
        _md("## 5. Train SFT Warmup (Assistant-Only Response Loss)"),
        _code(
            """import inspect
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

LOCAL_OUT = f"/content/runs/{OUTPUT_NAME}"
DRIVE_OUT = f"{DRIVE_WORKDIR}/checkpoints/{OUTPUT_NAME}"

cfg_kwargs = {
    "output_dir": LOCAL_OUT,
    "num_train_epochs": NUM_EPOCHS,
    "per_device_train_batch_size": PER_DEVICE_BATCH_SIZE,
    "per_device_eval_batch_size": PER_DEVICE_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "learning_rate": LEARNING_RATE,
    "warmup_ratio": WARMUP_RATIO,
    "lr_scheduler_type": "cosine",
    "optim": "adamw_8bit",
    "weight_decay": 0.01,
    "bf16": torch.cuda.is_bf16_supported(),
    "fp16": not torch.cuda.is_bf16_supported(),
    "logging_steps": 10,
    "eval_strategy": "steps",
    "eval_steps": 75,
    "save_strategy": "steps",
    "save_steps": 150,
    "save_total_limit": 2,
    "seed": SEED,
    "report_to": "none",
    "dataset_text_field": "text",
    "packing": False,
}

# Handle TRL version differences cleanly (`max_length` vs `max_seq_length`)
sft_cfg_sig = inspect.signature(SFTConfig.__init__).parameters
if "max_length" in sft_cfg_sig:
    cfg_kwargs["max_length"] = MAX_SEQ_LENGTH
elif "max_seq_length" in sft_cfg_sig:
    cfg_kwargs["max_seq_length"] = MAX_SEQ_LENGTH
if "eval_strategy" not in sft_cfg_sig and "evaluation_strategy" in sft_cfg_sig:
    cfg_kwargs["evaluation_strategy"] = cfg_kwargs.pop("eval_strategy")

sft_config = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_cfg_sig})

trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
trainer_kwargs = {
    "model": model,
    "train_dataset": train_ds,
    "eval_dataset": val_ds,
    "args": sft_config,
}
if "processing_class" in trainer_sig:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = SFTTrainer(**trainer_kwargs)

# Mask prompt tokens so SFT loss only trains on the fixed Rust code output
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)

train_result = trainer.train()
eval_metrics = trainer.evaluate()
print("SFT train metrics:", train_result.metrics)
print("SFT eval metrics:", eval_metrics)
"""
        ),
        _md("## 6. Quick Format Sanity Check on 3 Held-Out Validation Tasks"),
        _code(
            """import sys
sys.path.insert(0, "/content/knurl")
from verifier.rust_sandbox import extract_candidate_code

FastLanguageModel.for_inference(model)
for i in range(3):
    row = val_rows[i]
    prompt_msgs = row["messages"][:2]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=768,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    code, fmt_ok, err = extract_candidate_code(gen)
    print(f"[{i+1}] {row['task_id']} ({row['category']}): format_valid={fmt_ok} err={err!r} chars={len(code or '')}")
"""
        ),
        _md("## 7. Save SFT LoRA Checkpoint & Summary to Google Drive"),
        _code(
            """import json
import shutil

os.makedirs(DRIVE_OUT, exist_ok=True)
model.save_pretrained(DRIVE_OUT)
tokenizer.save_pretrained(DRIVE_OUT)

summary = {
    "base_model": BASE_MODEL,
    "output_dir": DRIVE_OUT,
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "num_epochs": NUM_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "load_in_4bit": LOAD_IN_4BIT,
    "train_count": len(train_rows),
    "val_count": len(val_rows),
    "train_metrics": train_result.metrics,
    "eval_metrics": eval_metrics,
}
with open(f"{DRIVE_OUT}/sft_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"Saved SFT LoRA adapter to {DRIVE_OUT}")
!ls -lh "{DRIVE_OUT}"
"""
        ),
    ]
    return _notebook(cells, gpu_note="A100")


def build_grpo_notebook() -> dict[str, Any]:
    cells = [
        _md(
            """# Knurl Phase 1 — Stage B & C: Verifiable Rust GRPO RL + GGUF Export

Runs compiler/test/clippy-verified **GRPO** post-training on `Qwen2.5-Coder-7B-Instruct` (starting from Stage A SFT LoRA), using Knurl's offline parallel Rust sandbox (`training/grpo_reward.py` + `verifier/parallel.py`).

**Reward function (`configs/rust_rewards.yaml`):**
- `+0.2` valid fenced ```` ```rust ```` block
- `+0.4` `cargo check --lib --offline` passes
- `+0.4` locked `cargo test --test eval_tests --offline` passes
- `+0.1` `cargo clippy --lib --offline -- -D warnings` passes
- `-1.0` anti-cheat penalty (`unsafe`, `todo!()`, `unimplemented!()`, `#[allow(...)]`, `#[cfg(test)]`, etc.)

**Recommended workflow:**
1. Start with `RUN_MODE = "pilot"` (`350` steps, ~1.5–2.5 hrs on A100) to confirm reward & pass-rate jump cleanly.
2. Switch to `RUN_MODE = "full"` (`1000` steps) with `RESUME_FROM_CHECKPOINT = True` to continue from step 350 to 1000.
3. Run the final cell to merge and export `Knurl-Rust-7B-Q4_K_M.gguf` + `Q8_0.gguf` straight to Google Drive!"""
        ),
        _code(
            """# === CONFIGURATION (edit here only) ===
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"  # Phase 1B switch: "Qwen/Qwen2.5-Coder-14B-Instruct"
DRIVE_WORKDIR = "/content/drive/MyDrive/knurl"
BUNDLE_PATH = f"{DRIVE_WORKDIR}/knurl_colab_bundle.tar.gz"

# Stage A SFT LoRA adapter (set to None to run GRPO directly from BASE_MODEL)
SFT_LORA_DIR = f"{DRIVE_WORKDIR}/checkpoints/knurl-rust-7b-sft-lora"

# Run scale: "pilot" (350 steps, ~1.5-2.5h A100) or "full" (1000 steps, ~4-6h A100)
RUN_MODE = "pilot"
RUN_NAME = "knurl-rust-7b-grpo-v1"
RESUME_FROM_CHECKPOINT = True

# Curriculum: "hard_weighted" (focuses GRPO variance on hard/tokio/serde/async_traits)
#             "all_shuffled"  (uniform over all 3,036 train tasks)
CURRICULUM_MODE = "hard_weighted"

# GRPO hyperparameters (keep PER_DEVICE_BATCH_SIZE divisible by NUM_GENERATIONS)
LORA_R = 32
LORA_ALPHA = 64
NUM_GENERATIONS = 8           # G rollouts per prompt
PER_DEVICE_BATCH_SIZE = 8     # 1 prompt x 8 rollouts per microbatch (clean for all TRL versions)
GRADIENT_ACCUMULATION_STEPS = 4  # 4 prompts = 32 rollouts per optimizer step
MAX_PROMPT_LENGTH = 1536
MAX_COMPLETION_LENGTH = 1024
KL_BETA = 0.04
LEARNING_RATE = 5e-6
TEMPERATURE = 0.8
SAVE_STEPS = 100
USE_VLLM = True               # Unsloth fast rollout engine (set False if vLLM hits version issues)
SEED = 42

# Export settings (Stage C)
EXPORT_GGUF = True
EXPORT_QUANTS = ["q4_k_m", "q8_0"]
HF_PUSH_REPO = None           # Optional: e.g. "your-org/Knurl-Rust-7B" (keep None for Drive-only)

MAX_STEPS = 350 if RUN_MODE == "pilot" else 1000
"""
        ),
        _md("## 1. Check Hardware, Mount Drive & Unpack Bundle"),
        _code(
            """import os
import torch
from google.colab import drive

assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Runtime -> A100."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
n_cpus = os.cpu_count() or 4
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | CPUs: {n_cpus}")

drive.mount("/content/drive")
DRIVE_RUN_DIR = f"{DRIVE_WORKDIR}/runs/{RUN_NAME}"
DRIVE_EXPORT_DIR = f"{DRIVE_WORKDIR}/exports/{RUN_NAME}"
os.makedirs(DRIVE_RUN_DIR, exist_ok=True)
os.makedirs(DRIVE_EXPORT_DIR, exist_ok=True)

assert os.path.exists(BUNDLE_PATH), f"Bundle not found: {BUNDLE_PATH}"
!rm -rf /content/knurl && mkdir -p /content
!tar -xzf "{BUNDLE_PATH}" -C /content
!ls -la /content/knurl /content/knurl/data
"""
        ),
        _md("## 2. Install Rust Toolchain & Pre-Warm Parallel Offline Cargo Cache (~2–3 min once)"),
        _code(
            """%%bash
set -euo pipefail
if ! command -v cargo >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --component clippy
fi
export PATH="$HOME/.cargo/bin:$PATH"
rustup component add clippy >/dev/null 2>&1 || true
rustc --version
cargo clippy --version
"""
        ),
        _code(
            """import os
import sys
import time
from pathlib import Path

os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{os.environ.get('PATH', '')}"
sys.path.insert(0, "/content/knurl")

from verifier.warm_cache import warm_cache
from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import DEFAULT_TARGET_DIR

t0 = time.perf_counter()
warm_cache(DEFAULT_TARGET_DIR, with_common_crates=True)

NUM_RUST_WORKERS = min(10, max(4, (os.cpu_count() or 8) - 2))
slots = prepare_worker_target_dirs(DEFAULT_TARGET_DIR, num_workers=NUM_RUST_WORKERS, refresh=True)
print(f"Warmed Cargo cache + {len(slots)} parallel worker slots in {time.perf_counter() - t0:.1f}s")
"""
        ),
        _md("## 3. Install Unsloth, TRL & vLLM"),
        _code(
            """!pip install -q --upgrade --no-cache-dir unsloth trl peft accelerate datasets pyyaml
if USE_VLLM:
    !pip install -q --no-cache-dir vllm
"""
        ),
        _md("## 4. Merge Stage A SFT LoRA (Local SSD) & Initialize GRPO Model"),
        _code(
            """import gc
from pathlib import Path
from unsloth import FastLanguageModel

# Merge SFT LoRA into fast ephemeral local SSD so vLLM fast_inference works cleanly
# without nested-adapter conflicts and without consuming Google Drive quota.
GRPO_BASE_PATH = BASE_MODEL
if SFT_LORA_DIR and Path(SFT_LORA_DIR).exists():
    merged_sft_dir = "/content/sft_merged_16bit"
    if not Path(merged_sft_dir).exists():
        print(f"Merging Stage A SFT LoRA from {SFT_LORA_DIR} -> {merged_sft_dir} ...")
        sft_model, sft_tok = FastLanguageModel.from_pretrained(
            model_name=SFT_LORA_DIR,
            max_seq_length=MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH,
            dtype=None,
            load_in_4bit=False,
        )
        sft_model.save_pretrained_merged(merged_sft_dir, sft_tok, save_method="merged_16bit")
        del sft_model, sft_tok
        gc.collect()
        torch.cuda.empty_cache()
    GRPO_BASE_PATH = merged_sft_dir
    print(f"Using merged SFT base: {GRPO_BASE_PATH}")
else:
    print(f"No SFT LoRA found at {SFT_LORA_DIR!r}; starting GRPO directly from {BASE_MODEL}")

is_14b = "14b" in BASE_MODEL.lower()
load_4bit = True if (vram_gb < 36 or (is_14b and vram_gb < 70)) else False

load_kwargs = {
    "model_name": GRPO_BASE_PATH,
    "max_seq_length": MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH,
    "load_in_4bit": load_4bit,
    "fast_inference": USE_VLLM,
    "max_lora_rank": LORA_R,
    "gpu_memory_utilization": 0.65 if USE_VLLM else 0.85,
}
model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0.0,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)
print("Model ready for GRPO.")
"""
        ),
        _md("## 5. Load GRPO Curriculum Dataset & Smoke-Test Parallel Rust Reward Scorer"),
        _code(
            """import json
from collections import Counter
from datasets import Dataset
from training.grpo_reward import ParallelRustRewardScorer, build_curriculum_rows

with open("/content/knurl/data/grpo_train.jsonl", "r", encoding="utf-8") as f:
    raw_grpo_rows = [json.loads(line) for line in f if line.strip()]

grpo_rows = build_curriculum_rows(
    raw_grpo_rows,
    mode=CURRICULUM_MODE,
    seed=SEED,
    max_est_prompt_tokens=MAX_PROMPT_LENGTH - 64,
)
print(f"GRPO rows ({CURRICULUM_MODE}): {len(grpo_rows)} (from {len(raw_grpo_rows)} unique tasks)")
print("Category mix:", dict(sorted(Counter(r["category"] for r in grpo_rows).items())))

grpo_dataset = Dataset.from_list(grpo_rows)

REWARD_LOG_PATH = f"{DRIVE_RUN_DIR}/grpo_reward_log.jsonl"
scorer = ParallelRustRewardScorer(
    rewards_config_path="/content/knurl/configs/rust_rewards.yaml",
    base_target_dir=DEFAULT_TARGET_DIR,
    num_workers=NUM_RUST_WORKERS,
    run_clippy=True,
    log_path=REWARD_LOG_PATH,
    verbose=True,
)

# 4-case smoke test before spending GPU steps (good=1.1, broken=0.2, anti-cheat=-1.0, prose=0.0)
sample = raw_grpo_rows[0]
with open("/content/knurl/data/sft_train.jsonl", "r", encoding="utf-8") as f:
    ref_map = {r["task_id"]: r["messages"][-1]["content"] for r in (json.loads(l) for l in f if l.strip())}

smoke_completions = [
    [{"role": "assistant", "content": ref_map[sample["task_id"]]}],
    [{"role": "assistant", "content": f"```rust\\n{sample['broken_code']}\\n```"}],
    [{"role": "assistant", "content": "```rust\\npub fn cheat() { todo!() }\\n```"}],
    [{"role": "assistant", "content": "Just add .clone() and it should work."}],
]
smoke_kwargs = {
    k: [sample[k]] * 4
    for k in ("task_id", "category", "error_code", "cargo_toml", "broken_code", "test_code", "compiler_error")
}
smoke_rewards = scorer(prompts=[sample["prompt"]] * 4, completions=smoke_completions, **smoke_kwargs)
print("Smoke-test rewards (expected [1.1, 0.2, -1.0, 0.0]):", smoke_rewards)
assert smoke_rewards == [1.1, 0.2, -1.0, 0.0], f"Unexpected smoke rewards: {smoke_rewards}"
# Reset step counter & clear smoke entry from log
scorer._step = 0
if os.path.exists(REWARD_LOG_PATH):
    os.remove(REWARD_LOG_PATH)
print("Rust GRPO verifier smoke test PASSED!")
"""
        ),
        _md("## 6. Run GRPO Training (Auto-Checkpointing to Google Drive)"),
        _code(
            """import glob
import inspect
from trl import GRPOConfig, GRPOTrainer

# Ensure effective generation batch is compatible with NUM_GENERATIONS
cfg_kwargs = {
    "output_dir": DRIVE_RUN_DIR,
    "max_steps": MAX_STEPS,
    "learning_rate": LEARNING_RATE,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "optim": "adamw_8bit",
    "weight_decay": 0.01,
    "per_device_train_batch_size": PER_DEVICE_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "num_generations": NUM_GENERATIONS,
    "max_prompt_length": MAX_PROMPT_LENGTH,
    "max_completion_length": MAX_COMPLETION_LENGTH,
    "temperature": TEMPERATURE,
    "beta": KL_BETA,
    "bf16": torch.cuda.is_bf16_supported(),
    "fp16": not torch.cuda.is_bf16_supported(),
    "use_vllm": USE_VLLM,
    "logging_steps": 1,
    "save_steps": SAVE_STEPS,
    "save_total_limit": 3,
    "seed": SEED,
    "report_to": "none",
}

grpo_cfg_sig = inspect.signature(GRPOConfig.__init__).parameters
training_args = GRPOConfig(**{k: v for k, v in cfg_kwargs.items() if k in grpo_cfg_sig})

trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
trainer_kwargs = {
    "model": model,
    "reward_funcs": [scorer],
    "args": training_args,
    "train_dataset": grpo_dataset,
}
if "processing_class" in trainer_sig:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = GRPOTrainer(**trainer_kwargs)

existing_ckpts = sorted(glob.glob(f"{DRIVE_RUN_DIR}/checkpoint-*"))
resume_arg = existing_ckpts[-1] if (RESUME_FROM_CHECKPOINT and existing_ckpts) else None
print(f"Starting GRPO (max_steps={MAX_STEPS}, resume={resume_arg})")

train_result = trainer.train(resume_from_checkpoint=resume_arg)
print("GRPO finished:", train_result.metrics)

# Save final GRPO LoRA adapter to Drive
FINAL_LORA_DIR = f"{DRIVE_RUN_DIR}/final_grpo_lora"
model.save_pretrained(FINAL_LORA_DIR)
tokenizer.save_pretrained(FINAL_LORA_DIR)
print(f"Saved final GRPO LoRA to {FINAL_LORA_DIR}")
"""
        ),
        _md("## 7. Inspect GRPO Reward & Pass-Rate Curve"),
        _code(
            """import json
import statistics

with open(REWARD_LOG_PATH, "r", encoding="utf-8") as f:
    logs = [json.loads(line) for line in f if line.strip()]

print(f"Logged {len(logs)} GRPO reward steps.")
if len(logs) >= 10:
    w = min(25, len(logs) // 3)
    first_w = logs[:w]
    last_w = logs[-w:]
    for metric in ("mean_reward", "compile_rate", "pass_rate", "clippy_rate", "anti_cheat_rate"):
        m0 = statistics.mean(x[metric] for x in first_w)
        m1 = statistics.mean(x[metric] for x in last_w)
        print(f"  {metric:16s}: first {w} = {m0:.3f} -> last {w} = {m1:.3f} (delta {m1 - m0:+.3f})")
    med_wall = statistics.median(x["verify_wall_s"] for x in logs)
    print(f"  median Rust verify wall time/step: {med_wall:.2f}s")
"""
        ),
        _md("## 8. Stage C — Merge & Export GGUF (`Q4_K_M` + `Q8_0`) to Google Drive"),
        _code(
            """import shutil
from pathlib import Path

if EXPORT_GGUF:
    local_export_dir = f"/content/exports/{RUN_NAME}"
    os.makedirs(local_export_dir, exist_ok=True)

    for q in EXPORT_QUANTS:
        print(f"\\nExporting merged GGUF ({q}) -> {local_export_dir} ...")
        model.save_pretrained_gguf(
            local_export_dir,
            tokenizer,
            quantization_method=q,
        )

    # Copy exported GGUFs to Google Drive
    ggufs = sorted(Path(local_export_dir).glob("*.gguf"))
    assert ggufs, f"No .gguf files generated in {local_export_dir}"
    for g in ggufs:
        dst = Path(DRIVE_EXPORT_DIR) / f"{RUN_NAME}-{g.name}"
        shutil.copy2(g, dst)
        print(f"Copied to Drive: {dst} ({dst.stat().st_size / (1024**3):.2f} GB)")

    if HF_PUSH_REPO:
        print(f"Pushing GGUFs to Hugging Face Hub: {HF_PUSH_REPO}")
        model.push_to_hub_gguf(HF_PUSH_REPO, tokenizer, quantization_method=EXPORT_QUANTS)

scorer.close()
print("\\nAll done! Download the Q4_K_M GGUF to Ubuntu ~/knurl/models/ and run:")
print(f"  ./scripts/run_ubuntu_eval.sh --gguf ~/knurl/models/{RUN_NAME}-Q4_K_M.gguf --model {RUN_NAME}-Q4_K_M --dataset data/eval_rust_v2.jsonl --results-dir eval/results/v2")
"""
        ),
    ]
    return _notebook(cells, gpu_note="A100")


def build_overnight_notebook() -> dict[str, Any]:
    cells = [
        _md(
            """# Knurl Phase 1 — 1-Click Overnight Run (Stage A SFT -> Stage B GRPO -> Stage C GGUF Export)

Unattended overnight pipeline for **Google Colab Pro+ / Ultra (A100 GPU)** with background execution:
1. **Stage A (SFT Warmup, ~20–30 min):** LoRA `r=32` on 3,037 verified Rust tasks (auto-skipped if already saved in Drive).
2. **Stage B (Verifiable Rust GRPO, ~2.5–3.5 hrs for 500 steps):** Parallel offline `cargo check` + `cargo test` + `clippy` reward scoring with Drive checkpointing every 100 steps.
3. **Stage C (Merge & Export, ~15 min):** Exports `Q4_K_M` (~4.4 GB) and `Q8_0` GGUFs to Google Drive.
4. **Auto-Disconnect:** Writes `overnight_status.json` to Drive and calls `runtime.unassign()` so you stop burning Compute Units the moment it finishes.

**2-Minute Setup:**
1. Upload `knurl_colab_bundle.tar.gz` (3.8 MB) to `MyDrive/knurl/knurl_colab_bundle.tar.gz`.
2. **Runtime -> Change runtime type -> A100 GPU**.
3. **Runtime -> Run all**, then close your laptop and sleep!"""
        ),
        _code(
            """# === CONFIGURATION (edit here only) ===
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DRIVE_WORKDIR = "/content/drive/MyDrive/knurl"
BUNDLE_PATH = f"{DRIVE_WORKDIR}/knurl_colab_bundle.tar.gz"
RUN_NAME = "knurl-rust-7b-v1"

# Overnight compute budget (~3.5-4.5 hrs total on A100, ~25-35 Compute Units)
SFT_EPOCHS = 2
GRPO_MAX_STEPS = 500           # Set 1000 for a full ~6-7 hr pass; re-running resumes cleanly
GRPO_SAVE_STEPS = 100
CURRICULUM_MODE = "hard_weighted"

# Shared LoRA & GRPO hyperparameters
LORA_R = 32
LORA_ALPHA = 64
SFT_MAX_SEQ_LENGTH = 3072
SFT_LR = 2e-4
GRPO_LR = 5e-6
NUM_GENERATIONS = 8
PER_DEVICE_GRPO_BATCH_SIZE = 8     # divisible by NUM_GENERATIONS
GRPO_GRAD_ACCUM = 4                # 4 prompts = 32 rollouts/step
MAX_PROMPT_LENGTH = 1536
MAX_COMPLETION_LENGTH = 1024
KL_BETA = 0.04
TEMPERATURE = 0.8
USE_VLLM = True
SEED = 42

# Stage C Export & Auto-Shutdown
EXPORT_QUANTS = ["q4_k_m", "q8_0"]
AUTO_DISCONNECT_ON_FINISH = True   # Calls runtime.unassign() when finished to save CUs
"""
        ),
        _md("## 1. Check GPU, Mount Drive & Unpack Bundle"),
        _code(
            """import gc
import glob
import inspect
import json
import os
import shutil
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
from google.colab import drive

T_START = time.perf_counter()
assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Runtime -> A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
n_cpus = os.cpu_count() or 4
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | CPUs: {n_cpus}")

drive.mount("/content/drive")
SFT_DRIVE_DIR = f"{DRIVE_WORKDIR}/checkpoints/{RUN_NAME}-sft-lora"
GRPO_DRIVE_DIR = f"{DRIVE_WORKDIR}/runs/{RUN_NAME}-grpo"
EXPORT_DRIVE_DIR = f"{DRIVE_WORKDIR}/exports/{RUN_NAME}"
STATUS_PATH = f"{GRPO_DRIVE_DIR}/overnight_status.json"

for d in (SFT_DRIVE_DIR, GRPO_DRIVE_DIR, EXPORT_DRIVE_DIR):
    os.makedirs(d, exist_ok=True)

assert os.path.exists(BUNDLE_PATH), f"Upload knurl_colab_bundle.tar.gz to {BUNDLE_PATH} first!"
print(f"Found bundle: {BUNDLE_PATH} ({os.path.getsize(BUNDLE_PATH)/1e6:.2f} MB)")

!rm -rf /content/knurl && mkdir -p /content
!tar -xzf "{BUNDLE_PATH}" -C /content

def write_status(stage: str, extra: dict | None = None) -> None:
    payload = {
        "run_name": RUN_NAME,
        "base_model": BASE_MODEL,
        "gpu": gpu_name,
        "stage": stage,
        "elapsed_minutes": round((time.perf_counter() - T_START) / 60.0, 2),
    }
    if extra:
        payload.update(extra)
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

write_status("initialized")
"""
        ),
        _md("## 2. Install Rust + Python Training Stack & Pre-Warm Parallel Cargo Cache"),
        _code(
            """%%bash
set -euo pipefail
if ! command -v cargo >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --component clippy
fi
export PATH="$HOME/.cargo/bin:$PATH"
rustup component add clippy >/dev/null 2>&1 || true
rustc --version && cargo clippy --version
"""
        ),
        _code(
            """!pip install -q --upgrade --no-cache-dir unsloth trl peft accelerate datasets pyyaml
if USE_VLLM:
    !pip install -q --no-cache-dir vllm

os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{os.environ.get('PATH', '')}"
sys.path.insert(0, "/content/knurl")

from verifier.warm_cache import warm_cache
from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import DEFAULT_TARGET_DIR

t0 = time.perf_counter()
warm_cache(DEFAULT_TARGET_DIR, with_common_crates=True)
NUM_RUST_WORKERS = min(10, max(4, (os.cpu_count() or 8) - 2))
prepare_worker_target_dirs(DEFAULT_TARGET_DIR, num_workers=NUM_RUST_WORKERS, refresh=True)
print(f"Rust cache + {NUM_RUST_WORKERS} worker slots ready in {time.perf_counter() - t0:.1f}s")
write_status("env_ready", {"num_rust_workers": NUM_RUST_WORKERS})
"""
        ),
        _md("## 3. Stage A — SFT Warmup LoRA (~20–30 min, auto-skips if already saved)"),
        _code(
            """from datasets import Dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

is_14b = "14b" in BASE_MODEL.lower()
LOAD_IN_4BIT = True if (vram_gb < 36 or (is_14b and vram_gb < 70)) else False
sft_metrics = {"skipped": False}

if Path(f"{SFT_DRIVE_DIR}/adapter_config.json").exists():
    print(f"Found existing SFT LoRA at {SFT_DRIVE_DIR} — skipping Stage A.")
    sft_metrics = {"skipped": True}
else:
    write_status("stage_a_sft_running")
    with open("/content/knurl/data/sft_train.jsonl", "r", encoding="utf-8") as f:
        sft_train_rows = [json.loads(l) for l in f if l.strip()]
    with open("/content/knurl/data/sft_val.jsonl", "r", encoding="utf-8") as f:
        sft_val_rows = [json.loads(l) for l in f if l.strip()]

    sft_model, sft_tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=SFT_MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=LOAD_IN_4BIT,
    )
    sft_model = FastLanguageModel.get_peft_model(
        sft_model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    def _fmt_chat(batch):
        return {
            "text": [
                sft_tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                for m in batch["messages"]
            ]
        }

    train_ds = Dataset.from_list(sft_train_rows).map(_fmt_chat, batched=True)
    val_ds = Dataset.from_list(sft_val_rows).map(_fmt_chat, batched=True)

    sft_cfg_sig = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = {
        "output_dir": f"/content/runs/{RUN_NAME}-sft",
        "num_train_epochs": SFT_EPOCHS,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": SFT_LR,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "bf16": torch.cuda.is_bf16_supported(),
        "fp16": not torch.cuda.is_bf16_supported(),
        "logging_steps": 15,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_strategy": "no",
        "seed": SEED,
        "report_to": "none",
        "dataset_text_field": "text",
        "packing": False,
    }
    if "max_length" in sft_cfg_sig:
        cfg_kwargs["max_length"] = SFT_MAX_SEQ_LENGTH
    elif "max_seq_length" in sft_cfg_sig:
        cfg_kwargs["max_seq_length"] = SFT_MAX_SEQ_LENGTH
    if "eval_strategy" not in sft_cfg_sig and "evaluation_strategy" in sft_cfg_sig:
        cfg_kwargs["evaluation_strategy"] = cfg_kwargs.pop("eval_strategy")

    sft_cfg = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_cfg_sig})
    tr_sig = inspect.signature(SFTTrainer.__init__).parameters
    tr_kwargs = {"model": sft_model, "train_dataset": train_ds, "eval_dataset": val_ds, "args": sft_cfg}
    tr_kwargs["processing_class" if "processing_class" in tr_sig else "tokenizer"] = sft_tokenizer

    sft_trainer = SFTTrainer(**tr_kwargs)
    sft_trainer = train_on_responses_only(
        sft_trainer,
        instruction_part="<|im_start|>user\\n",
        response_part="<|im_start|>assistant\\n",
    )
    tr_res = sft_trainer.train()
    ev_res = sft_trainer.evaluate()
    sft_metrics = {"train": tr_res.metrics, "eval": ev_res}

    sft_model.save_pretrained(SFT_DRIVE_DIR)
    sft_tokenizer.save_pretrained(SFT_DRIVE_DIR)
    with open(f"{SFT_DRIVE_DIR}/sft_summary.json", "w", encoding="utf-8") as f:
        json.dump(sft_metrics, f, indent=2)
    print(f"Stage A SFT complete -> saved to {SFT_DRIVE_DIR}")

    del sft_trainer, sft_model, sft_tokenizer
    gc.collect()
    torch.cuda.empty_cache()

write_status("stage_a_sft_done", {"sft_metrics": sft_metrics})
"""
        ),
        _md("## 4. Stage B & C — Merge SFT Locally, Run Verifiable Rust GRPO, & Export GGUFs"),
        _code(
            """from trl import GRPOConfig, GRPOTrainer
from training.grpo_reward import ParallelRustRewardScorer, build_curriculum_rows

REWARD_LOG_PATH = f"{GRPO_DRIVE_DIR}/grpo_reward_log.jsonl"
scorer = None

try:
    write_status("stage_b_merging_sft_local")
    merged_sft_dir = "/content/sft_merged_16bit"
    if not Path(merged_sft_dir).exists():
        m_sft, tok_sft = FastLanguageModel.from_pretrained(
            model_name=SFT_DRIVE_DIR,
            max_seq_length=MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH,
            dtype=None,
            load_in_4bit=False,
        )
        m_sft.save_pretrained_merged(merged_sft_dir, tok_sft, save_method="merged_16bit")
        del m_sft, tok_sft
        gc.collect()
        torch.cuda.empty_cache()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=merged_sft_dir,
        max_seq_length=MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        fast_inference=USE_VLLM,
        max_lora_rank=LORA_R,
        gpu_memory_utilization=0.65 if USE_VLLM else 0.85,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    with open("/content/knurl/data/grpo_train.jsonl", "r", encoding="utf-8") as f:
        raw_grpo_rows = [json.loads(l) for l in f if l.strip()]
    grpo_rows = build_curriculum_rows(
        raw_grpo_rows,
        mode=CURRICULUM_MODE,
        seed=SEED,
        max_est_prompt_tokens=MAX_PROMPT_LENGTH - 64,
    )
    grpo_dataset = Dataset.from_list(grpo_rows)

    scorer = ParallelRustRewardScorer(
        rewards_config_path="/content/knurl/configs/rust_rewards.yaml",
        base_target_dir=DEFAULT_TARGET_DIR,
        num_workers=NUM_RUST_WORKERS,
        run_clippy=True,
        log_path=REWARD_LOG_PATH,
        verbose=True,
    )

    # Fast 4-case verifier smoke test before starting GRPO
    sample = raw_grpo_rows[0]
    with open("/content/knurl/data/sft_train.jsonl", "r", encoding="utf-8") as f:
        ref_map = {r["task_id"]: r["messages"][-1]["content"] for r in (json.loads(l) for l in f if l.strip())}
    smoke_rewards = scorer(
        prompts=[sample["prompt"]] * 4,
        completions=[
            [{"role": "assistant", "content": ref_map[sample["task_id"]]}],
            [{"role": "assistant", "content": f"```rust\\n{sample['broken_code']}\\n```"}],
            [{"role": "assistant", "content": "```rust\\npub fn x() { todo!() }\\n```"}],
            [{"role": "assistant", "content": "Just add clone."}],
        ],
        **{
            k: [sample[k]] * 4
            for k in ("task_id", "category", "error_code", "cargo_toml", "broken_code", "test_code", "compiler_error")
        },
    )
    assert smoke_rewards == [1.1, 0.2, -1.0, 0.0], f"Smoke test failed: {smoke_rewards}"
    scorer._step = 0
    if os.path.exists(REWARD_LOG_PATH):
        os.remove(REWARD_LOG_PATH)
    print("GRPO verifier smoke test PASSED!")

    write_status("stage_b_grpo_running", {"grpo_max_steps": GRPO_MAX_STEPS})
    grpo_cfg_sig = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs = {
        "output_dir": GRPO_DRIVE_DIR,
        "max_steps": GRPO_MAX_STEPS,
        "learning_rate": GRPO_LR,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "per_device_train_batch_size": PER_DEVICE_GRPO_BATCH_SIZE,
        "gradient_accumulation_steps": GRPO_GRAD_ACCUM,
        "num_generations": NUM_GENERATIONS,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "temperature": TEMPERATURE,
        "beta": KL_BETA,
        "bf16": torch.cuda.is_bf16_supported(),
        "fp16": not torch.cuda.is_bf16_supported(),
        "use_vllm": USE_VLLM,
        "logging_steps": 1,
        "save_steps": GRPO_SAVE_STEPS,
        "save_total_limit": 3,
        "seed": SEED,
        "report_to": "none",
    }
    grpo_args = GRPOConfig(**{k: v for k, v in grpo_kwargs.items() if k in grpo_cfg_sig})
    tr_sig = inspect.signature(GRPOTrainer.__init__).parameters
    tr_kwargs = {
        "model": model,
        "reward_funcs": [scorer],
        "args": grpo_args,
        "train_dataset": grpo_dataset,
    }
    tr_kwargs["processing_class" if "processing_class" in tr_sig else "tokenizer"] = tokenizer
    trainer = GRPOTrainer(**tr_kwargs)

    existing_ckpts = sorted(glob.glob(f"{GRPO_DRIVE_DIR}/checkpoint-*"))
    resume_arg = existing_ckpts[-1] if existing_ckpts else None
    grpo_res = trainer.train(resume_from_checkpoint=resume_arg)

    # Save final GRPO LoRA adapter
    final_lora = f"{GRPO_DRIVE_DIR}/final_grpo_lora"
    model.save_pretrained(final_lora)
    tokenizer.save_pretrained(final_lora)

    # Stage C: Export merged GGUFs to Google Drive
    write_status("stage_c_exporting_gguf", {"grpo_metrics": grpo_res.metrics})
    local_export_dir = f"/content/exports/{RUN_NAME}"
    os.makedirs(local_export_dir, exist_ok=True)
    for q in EXPORT_QUANTS:
        print(f"Exporting GGUF ({q}) ...")
        model.save_pretrained_gguf(local_export_dir, tokenizer, quantization_method=q)

    exported_files = []
    for g in sorted(Path(local_export_dir).glob("*.gguf")):
        dst = Path(EXPORT_DRIVE_DIR) / f"{RUN_NAME}-{g.name}"
        shutil.copy2(g, dst)
        exported_files.append({"path": str(dst), "size_gb": round(dst.stat().st_size / (1024**3), 2)})
        print(f"Copied to Drive: {dst}")

    # Summarize reward curve for morning review
    reward_summary = {}
    if os.path.exists(REWARD_LOG_PATH):
        with open(REWARD_LOG_PATH, "r", encoding="utf-8") as f:
            logs = [json.loads(l) for l in f if l.strip()]
        if len(logs) >= 10:
            w = min(25, len(logs) // 3)
            reward_summary = {
                "logged_steps": len(logs),
                "start_mean_reward": round(statistics.mean(x["mean_reward"] for x in logs[:w]), 4),
                "end_mean_reward": round(statistics.mean(x["mean_reward"] for x in logs[-w:]), 4),
                "start_pass_rate": round(statistics.mean(x["pass_rate"] for x in logs[:w]), 4),
                "end_pass_rate": round(statistics.mean(x["pass_rate"] for x in logs[-w:]), 4),
                "end_anti_cheat_rate": round(statistics.mean(x["anti_cheat_rate"] for x in logs[-w:]), 4),
            }

    write_status(
        "completed",
        {
            "sft_metrics": sft_metrics,
            "grpo_metrics": grpo_res.metrics,
            "reward_summary": reward_summary,
            "exported_ggufs": exported_files,
        },
    )
    print("\\nOVERNIGHT RUN COMPLETED SUCCESSFULLY!")
    print(json.dumps(reward_summary, indent=2))
except Exception as exc:
    write_status("failed", {"error": repr(exc), "traceback": traceback.format_exc()})
    print(f"OVERNIGHT RUN FAILED: {exc!r} — traceback saved to {STATUS_PATH}")
    if AUTO_DISCONNECT_ON_FINISH:
        print("Flushing Drive and disconnecting runtime in 15s to avoid idle GPU burn...")
        time.sleep(15)
        from google.colab import runtime
        runtime.unassign()
    raise
finally:
    if scorer is not None:
        scorer.close()
"""
        ),
        _md("## 5. Auto-Disconnect Runtime (Saves Compute Units Once Finished)"),
        _code(
            """if AUTO_DISCONNECT_ON_FINISH:
    print("Flushing Drive and disconnecting Colab runtime in 15 seconds to save Compute Units...")
    time.sleep(15)
    from google.colab import runtime
    runtime.unassign()
"""
        ),
    ]
    return _notebook(cells, gpu_note="A100")


def main() -> None:
    sft_path = TRAINING_DIR / "colab_sft_lora.ipynb"
    grpo_path = TRAINING_DIR / "colab_grpo_rust.ipynb"
    overnight_path = TRAINING_DIR / "colab_overnight_sft_grpo.ipynb"

    sft_nb = build_sft_notebook()
    grpo_nb = build_grpo_notebook()
    overnight_nb = build_overnight_notebook()

    sft_path.write_text(json.dumps(sft_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    grpo_path.write_text(json.dumps(grpo_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    overnight_path.write_text(json.dumps(overnight_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {sft_path} ({len(sft_nb['cells'])} cells)")
    print(f"Wrote {grpo_path} ({len(grpo_nb['cells'])} cells)")
    print(f"Wrote {overnight_path} ({len(overnight_nb['cells'])} cells)")


if __name__ == "__main__":
    main()
