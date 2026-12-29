"""Single-worker verified GRPO. Run only on an isolated Linux training worker."""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.grpo_workflow_reward import (
    evaluate_group_variance, score_diff_completion, score_testgen_completion,
)
from training.workflow_pool import exclusions, guard_path, pool


@dataclass
class Canary:
    size: int = 4
    minimum: float = .20
    groups: int = 0
    mixed: int = 0

    def observe(self, rewards):
        if len(rewards) % self.size:
            raise ValueError("Incomplete rollout group")
        for i in range(0, len(rewards), self.size):
            self.groups += 1
            self.mixed += evaluate_group_variance(rewards[i:i + self.size])

    def abort(self, step):
        return step == 20 and (not self.groups or self.mixed / self.groups < self.minimum)


def workflow_reward(bit, gate):
    score = score_diff_completion if bit == "diff" else score_testgen_completion

    def verified(completions, task_json, **kwargs):
        rewards = []
        for answer, task in zip(completions, task_json, strict=True):
            if isinstance(answer, list):
                answer = answer[-1]["content"]
            result = score(json.loads(task), answer)
            if result.get("infra_error"):
                raise RuntimeError(result["infra_error"])
            rewards.append(result["reward"])
        gate.observe(rewards)
        return rewards

    return verified


def export(args, adapter):
    from huggingface_hub import snapshot_download
    base = Path(args.base_model)
    if not base.is_dir():
        base = Path(snapshot_download(args.base_model, local_files_only=True))
    output = args.output_dir / f"{args.bit}-lora.gguf"
    subprocess.run([sys.executable, str(args.llama_cpp_dir / "convert_lora_to_gguf.py"),
                    str(adapter), "--base", str(base), "--outfile", str(output),
                    "--outtype", "f16"], check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    if not output.stat().st_size:
        raise RuntimeError("Empty GGUF export")


def train(args, rows):
    try:
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                                  AutoTokenizer, TrainerCallback)
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise SystemExit(f"Training requires torch, datasets, PEFT, transformers and TRL ({exc})") from exc

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise SystemExit("Use a single worker so each reward batch contains complete groups")
    gate = Canary(args.group_size, args.min_mixed_group_rate)

    class CheckCanary(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if gate.abort(state.global_step):
                raise RuntimeError(f"Canary failed at step 20: {gate.mixed}/{gate.groups} mixed groups")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([
        dict(prompt=tokenizer.apply_chat_template(messages, tokenize=False,
             add_generation_prompt=True, enable_thinking=False), task_json=json.dumps(row))
        for row, messages in rows
    ])
    config = AutoConfig.from_pretrained(args.base_model)
    factory = (AutoModelForImageTextToText if hasattr(config, "vision_config")
               else AutoModelForCausalLM)
    base = factory.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(args.resume_lora_dir), is_trainable=True)
    model.enable_input_require_grads()
    config = GRPOConfig(
        output_dir=str(args.output_dir), num_generations=args.group_size,
        per_device_train_batch_size=args.group_size, gradient_accumulation_steps=1,
        max_steps=args.max_steps, learning_rate=args.lr, beta=args.kl_beta,
        max_completion_length=2048, remove_unused_columns=False, bf16=True,
        report_to="none", logging_steps=1, save_steps=20,
    )
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=config,
                          train_dataset=dataset, reward_funcs=workflow_reward(args.bit, gate),
                          callbacks=[CheckCanary()])
    trainer.train()
    adapter = args.output_dir / "adapter"
    trainer.save_model(str(adapter))
    if args.export_gguf:
        export(args, adapter)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bit", choices=("diff", "testgen"))
    p.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--resume-lora-dir", type=Path)
    p.add_argument("--prompts-jsonl", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--kl-beta", type=float, default=.04)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--max-wall-hours", type=float, default=4.)
    p.add_argument("--min-mixed-group-rate", type=float, default=.2)
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        gate = Canary()
        for i in range(20):
            gate.observe([0., 0., 0., float(i < 3)])
        assert gate.abort(20) and not gate.abort(19)
        print("Canary self-test passed")
        return
    if not args.bit or not args.prompts_jsonl:
        p.error("Provide --bit and --prompts-jsonl")
    if (args.group_size < 2 or args.max_steps < 1 or not 0 <= args.min_mixed_group_rate <= 1
            or not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        p.error("Invalid group size, steps, mixed rate or time limit")
    if not args.dry_run:
        if not args.output_dir or not args.resume_lora_dir:
            p.error("Training requires --output-dir and --resume-lora-dir")
        guard_path(args.output_dir)
        guard_path(args.resume_lora_dir)
        if not (args.resume_lora_dir / "adapter_config.json").is_file():
            p.error("Missing PEFT adapter_config.json")
        # Kernel-enforced deadline also covers blocked native GPU operations.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, args.max_wall_hours * 3600)
    rows = list(pool(args.bit, args.prompts_jsonl, exclusions()))
    if not rows:
        p.error("Empty training pool")
    if args.dry_run:
        print(f"{args.bit}: {len(rows)} clean prompts, group size {args.group_size}")
        return
    train(args, rows)


if __name__ == "__main__":
    main()
