from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import ConfigError, require


def _release_root() -> Path:
    configured = os.getenv("CARE_ROOT")
    candidates = [Path(configured)] if configured else []
    candidates.extend((Path(__file__).resolve().parents[2], Path.cwd()))
    for candidate in candidates:
        if (candidate / "third_party").is_dir():
            return candidate
    raise ConfigError("Cannot locate CARE/third_party; run from the release root or set CARE_ROOT")


def _global_batch(config: dict[str, Any]) -> tuple[int, int, int, int]:
    runtime = config.get("runtime", {})
    training = config.get("training", {})
    world = int(runtime.get("gpus", 1))
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    expected = int(training.get("global_batch_size", world * accumulation))
    per_device_value = training.get("per_device_batch_size")
    if per_device_value is None:
        divisor = world * accumulation
        if divisor <= 0 or expected % divisor:
            raise ConfigError(f"global_batch_size {expected} is not divisible by world size {world} and accumulation {accumulation}")
        per_device = expected // divisor
    else:
        per_device = int(per_device_value)
    actual = world * per_device * accumulation
    if min(world, per_device, accumulation, expected) <= 0 or actual != expected:
        raise ConfigError(f"Global batch mismatch: {world} * {per_device} * {accumulation} = {actual}, expected {expected}")
    return world, per_device, accumulation, expected


def build_training_command(config: dict[str, Any]) -> list[str]:
    require(config, "stage", "model", "data", "training")
    root = _release_root()
    third_party = root / "third_party"
    stage = config["stage"]
    world, per_device, accumulation, _ = _global_batch(config)
    model = config["model"]
    data = config["data"]
    training = config["training"]
    output = str(config.get("output_dir", f"outputs/{stage}"))
    report_to = "wandb" if config.get("logging", {}).get("wandb", False) else "none"
    if stage in {"entity_dapo", "egvqa_dapo"}:
        entry = third_party / "open_r1" / "open_r1" / "grpo_jsonl.py"
        paths = data.get("paths") or [data.get("path")]
        roots = data.get("image_roots") or [data.get("image_root")]
        if not all(paths) or not all(roots) or len(paths) != len(roots):
            raise ConfigError("DAPO configs require equally sized data paths and image roots")
        rewards = training.get("rewards", ["accuracy", "format"])
        command = [
            "torchrun", f"--nproc_per_node={world}", str(entry),
            "--output_dir", output, "--run_name", str(config.get("run_name", stage)),
            "--model_name_or_path", str(model["name_or_path"]),
            "--data_file_paths", ":".join(map(str, paths)), "--image_folders", ":".join(map(str, roots)),
            "--task_type", str(config.get("task_type", "closed_answer")),
            "--per_device_train_batch_size", str(per_device), "--gradient_accumulation_steps", str(accumulation),
            "--num_generations", str(training.get("num_generations", 8)),
            "--max_completion_length", str(training.get("max_completion_length", 2048)),
            "--max_anyres_num", str(training.get("max_anyres_num", 6)), "--max_pixels", str(training.get("max_pixels", 16384)),
            "--attn_implementation", str(training.get("attn_implementation", "flash_attention_2")),
            "--learning_rate", str(training.get("learning_rate", 1e-5)), "--reward_funcs", *map(str, rewards),
            "--lr_scheduler_type", str(training.get("lr_scheduler_type", "linear")),
            "--use_dapo", "true", "--epsilon", str(training.get("epsilon_low", 0.2)),
            "--epsilon_high", str(training.get("epsilon_high", 0.28)), "--beta", str(training.get("beta", 0.0)),
            "--use_peft", "true", "--lora_r", str(model.get("lora_rank", 32)),
            "--lora_alpha", str(model.get("lora_alpha", 64)), "--lora_dropout", str(model.get("lora_dropout", 0.05)),
            "--lora_task_type", "CAUSAL_LM",
            "--freeze_vision_modules", "true", "--gradient_checkpointing", "true", "--bf16",
            "--data_seed", str(training.get("seed", 42)), "--seed", str(training.get("seed", 42)),
            "--save_strategy", "steps", "--save_steps", str(training.get("save_steps", 100)),
            "--save_total_limit", str(training.get("save_total_limit", 2)), "--logging_steps", str(training.get("logging_steps", 1)),
            "--deepspeed", str(third_party / "open_r1" / "deepspeed" / "zero2.json"), "--report_to", report_to,
        ]
        command += ["--max_steps", str(training["max_steps"])] if training.get("max_steps") else ["--num_train_epochs", str(training.get("epochs", 1))]
        if stage == "entity_dapo":
            command += ["--is_reward_customized_from_vlm_module", "true"]
        if "cot_length_cap" in training:
            command += ["--cot_length_cap", str(training["cot_length_cap"])]
        if config.get("system_prompt_type"):
            command += ["--system_prompt_type", str(config["system_prompt_type"])]
        return command
    if stage == "segmenter":
        entry = third_party / "sa_med2d" / "train_sam_med2d.py"
        require(data, "path")
        require(model, "sam_checkpoint")
        return [
            sys.executable, str(entry), "--work_dir", output, "--run_name", str(config.get("run_name", "care-segmenter")),
            "--epochs", str(training.get("epochs", 30)), "--lr", str(training.get("learning_rate", 8e-5)),
            "--data_path", str(data["path"]), "--sam_checkpoint", str(model["sam_checkpoint"]), "--batch_size", str(per_device),
            "--weight_decay", str(training.get("weight_decay", 0.1)), "--lr_scheduler", "cosine", "--ft_text_prompt", "--text_embed_dim", "768",
            "--tune_text_encoder", "--skip_decoder_iter", "--use_large", "--detailed_text_prompt", "--layer_wise_fusion", "--use_all_text_tokens",
            "--mask_num", "1", "--modality_embedding", "--ft_all_image_encoder", "--linear_text_prompt_proj", "--freeze_text_encoder_layers", "12",
            "--single_entity", "--extra_info_prob", "0.0", "--info_prob_drop", "0.0", "--merge_masks", "--freeze_embeddings", "--image_modality", "ct", "dermoscopy", "pet",
        ] + (["--use_wandb"] if report_to == "wandb" else [])
    if stage == "egvqa_sft":
        entry = third_party / "internvl" / "internvl" / "train" / "internvl_chat_finetune.py"
        require(data, "meta_path")
        return [
            "torchrun", f"--nproc_per_node={world}", str(entry), "--model_name_or_path", str(model["name_or_path"]), "--output_dir", output,
            "--meta_path", str(data["meta_path"]), "--conv_style", "internvl2_5", "--force_image_size", "448", "--max_dynamic_patch", "12",
            "--down_sample_ratio", "0.5", "--drop_path_rate", "0.0", "--vision_select_layer", "-1", "--ps_version", "v2",
            "--use_fast_tokenizer", "False", "--overwrite_output_dir", "True",
            "--freeze_llm", "True", "--freeze_mlp", "False", "--freeze_backbone", "True", "--use_backbone_lora", str(model.get("lora_rank", 16)),
            "--use_llm_lora", str(model.get("lora_rank", 16)), "--num_train_epochs", str(training.get("epochs", 1)),
            "--per_device_train_batch_size", str(per_device), "--gradient_accumulation_steps", str(accumulation), "--learning_rate", str(training.get("learning_rate", 2e-5)),
            "--weight_decay", str(training.get("weight_decay", 0.05)), "--warmup_ratio", str(training.get("warmup_ratio", 0.03)),
            "--lr_scheduler_type", "cosine", "--max_seq_length", str(training.get("max_sequence_length", 16384)), "--bf16", "True", "--grad_checkpoint", "True",
            "--dynamic_image_size", "True", "--use_thumbnail", "True", "--do_train", "True", "--evaluation_strategy", "no",
            "--dataloader_num_workers", str(training.get("dataloader_num_workers", 4)), "--group_by_length", "True",
            "--save_strategy", "steps", "--save_steps", str(training.get("save_steps", 200)), "--save_total_limit", str(training.get("save_total_limit", 1)),
            "--logging_steps", str(training.get("logging_steps", 1)), "--seed", str(training.get("seed", 42)),
            "--deepspeed", str(third_party / "internvl" / "zero_stage1_config.json"), "--report_to", report_to,
        ]
    raise ConfigError(f"Unsupported training stage: {stage}")


def run_training(config: dict[str, Any], dry_run: bool = False) -> list[str]:
    command = build_training_command(config)
    if not dry_run:
        if config.get("logging", {}).get("wandb", False) and not os.getenv("WANDB_API_KEY"):
            raise ConfigError("W&B logging is enabled but WANDB_API_KEY is not set")
        third_party = _release_root() / "third_party"
        environment = os.environ.copy()
        python_paths = [str(third_party / "open_r1"), str(third_party / "internvl"), str(third_party / "sa_med2d")]
        environment["PYTHONPATH"] = os.pathsep.join(python_paths + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
        subprocess.run(command, check=True, env=environment)
    return command


def render_command(command: list[str]) -> str:
    return shlex.join(command)
