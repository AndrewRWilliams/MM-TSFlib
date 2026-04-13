from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
from bisect import bisect_right
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from data_provider.data_loader import Dataset_Custom


logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("finetune_dualchronos")


TASK_GROUPS = {
    "Agriculture": {
        "data_path": "US_RetailBroilerComposite_Month.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Climate": {
        "data_path": "US_precipitation_month.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Economy": {
        "data_path": "US_TradeBalance_Month.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Energy": {
        "data_path": "US_GasolinePrice_Week.csv",
        "freq": "W",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Environment": {
        "data_path": "NewYork_AQI_Day.csv",
        "freq": "D",
        "seq_len": 96,
        "label_len": 48,
        "pred_lens": [48, 96, 192, 336],
    },
    "Public_Health": {
        "data_path": "US_FLURATIO_Week.csv",
        "freq": "W",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Security": {
        "data_path": "US_FEMAGrant_Month.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "SocialGood": {
        "data_path": "Unadj_UnemploymentRate_ALL_processed.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Traffic": {
        "data_path": "US_VMT_Month.csv",
        "freq": "MS",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
}


@dataclass(frozen=True)
class TaskSpec:
    domain: str
    root_path: str
    data_path: str
    freq: str
    seq_len: int
    label_len: int
    pred_len: int
    text_len: int

    @property
    def task_name(self) -> str:
        return f"{self.domain}/pred_{self.pred_len}"


def _normalize_text(raw_text: Any) -> str:
    if isinstance(raw_text, np.ndarray):
        if raw_text.size == 1:
            return _normalize_text(raw_text.reshape(-1)[0])
        return "\n".join(_normalize_text(item) for item in raw_text.tolist())
    if isinstance(raw_text, (list, tuple)):
        if not raw_text:
            return ""
        return _normalize_text(raw_text[0])
    if isinstance(raw_text, bytes):
        raw_text = raw_text.decode("utf-8")
    if raw_text is None:
        return ""
    return str(raw_text).strip()


def _to_timestamp_strings(values: Iterable[int]) -> list[str]:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    timestamps = pd.to_datetime(arr, unit="ns", utc=False)
    return [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps]


def _build_dataset_args(text_len: int) -> SimpleNamespace:
    return SimpleNamespace(use_closedllm=0, text_len=text_len)


class MMTSFlibTaskDataset(Dataset):
    def __init__(self, spec: TaskSpec, split: str):
        self.spec = spec
        self.split = split
        self.dataset = Dataset_Custom(
            args=_build_dataset_args(spec.text_len),
            root_path=spec.root_path,
            flag=split,
            size=[spec.seq_len, spec.label_len, spec.pred_len],
            features="S",
            data_path=spec.data_path,
            target="OT",
            scale=False,
            timeenc=0,
            freq=spec.freq,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def _get_text(self, index: int) -> str:
        text = self.dataset.get_text(np.array([index]))
        return _normalize_text(text)

    def _make_record(self, index: int) -> dict[str, Any]:
        (
            seq_x,
            seq_y,
            _seq_x_mark,
            _seq_y_mark,
            x_timestamps,
            y_timestamps,
            raw_index,
        ) = self.dataset[index]
        past_target = np.asarray(seq_x, dtype=np.float32).reshape(-1).tolist()
        future_target = (
            np.asarray(seq_y[-self.spec.pred_len :, :], dtype=np.float32).reshape(-1).tolist()
        )
        past_timestamp = _to_timestamp_strings(x_timestamps)
        future_timestamp = _to_timestamp_strings(y_timestamps[-self.spec.pred_len :])
        context = self._get_text(index)

        return {
            "past_target": past_target,
            "future_target": future_target,
            "past_timestamp": past_timestamp,
            "future_timestamp": future_timestamp,
            "context_abs": context,
            "freq": self.spec.freq,
            "metadata": {
                "domain": self.spec.domain,
                "task_name": self.spec.task_name,
                "split": self.split,
                "data_path": self.spec.data_path,
                "root_path": self.spec.root_path,
                "seq_len": self.spec.seq_len,
                "label_len": self.spec.label_len,
                "pred_len": self.spec.pred_len,
                "raw_index": int(raw_index),
                "window_index": int(index),
            },
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._make_record(index)


class ConcatWindowDataset(Dataset):
    def __init__(self, task_datasets: list[MMTSFlibTaskDataset]):
        self.task_datasets = task_datasets
        self.cumulative_sizes = []
        total = 0
        for dataset in task_datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        task_idx = bisect_right(self.cumulative_sizes, index)
        prev = self.cumulative_sizes[task_idx - 1] if task_idx > 0 else 0
        return self.task_datasets[task_idx][index - prev]


class BalancedTaskDataset(Dataset):
    def __init__(
        self,
        task_datasets: list[MMTSFlibTaskDataset],
        seed: int,
        per_task_cap: int | None = None,
        repeat_to_max: bool = True,
    ):
        self.task_datasets = task_datasets
        self.seed = seed
        self.index_map: list[tuple[int, int]] = []

        if not task_datasets:
            return

        rng = random.Random(seed)
        lengths = [len(dataset) for dataset in task_datasets]
        if per_task_cap is None:
            target = max(lengths) if repeat_to_max else min(lengths)
        else:
            target = per_task_cap

        for task_idx, dataset in enumerate(task_datasets):
            indices = list(range(len(dataset)))
            rng.shuffle(indices)
            if not indices:
                continue
            if repeat_to_max and len(indices) < target:
                repeats = math.ceil(target / len(indices))
                expanded = (indices * repeats)[:target]
            else:
                expanded = indices[: min(target, len(indices))]
            for local_idx in expanded:
                self.index_map.append((task_idx, local_idx))

        rng.shuffle(self.index_map)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> dict[str, Any]:
        task_idx, local_idx = self.index_map[index]
        return self.task_datasets[task_idx][local_idx]


def build_task_specs(data_root: Path, text_len: int, domains: list[str] | None) -> list[TaskSpec]:
    selected_domains = domains or list(TASK_GROUPS.keys())
    specs: list[TaskSpec] = []
    for domain in selected_domains:
        if domain not in TASK_GROUPS:
            raise ValueError(f"Unknown domain: {domain}")
        group = TASK_GROUPS[domain]
        root_path = str((data_root / domain).resolve())
        for pred_len in group["pred_lens"]:
            specs.append(
                TaskSpec(
                    domain=domain,
                    root_path=root_path,
                    data_path=group["data_path"],
                    freq=group["freq"],
                    seq_len=group["seq_len"],
                    label_len=group["label_len"],
                    pred_len=pred_len,
                    text_len=text_len,
                )
            )
    return specs


def summarize_task_datasets(task_datasets: list[MMTSFlibTaskDataset]) -> list[dict[str, Any]]:
    rows = []
    for dataset in task_datasets:
        rows.append(
            {
                "task_name": dataset.spec.task_name,
                "domain": dataset.spec.domain,
                "data_path": dataset.spec.data_path,
                "split": dataset.split,
                "seq_len": dataset.spec.seq_len,
                "label_len": dataset.spec.label_len,
                "pred_len": dataset.spec.pred_len,
                "freq": dataset.spec.freq,
                "count": len(dataset),
            }
        )
    return rows


def export_windows_jsonl(output_path: Path, dataset: Dataset) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        for index in range(len(dataset)):
            handle.write(json.dumps(dataset[index]) + "\n")


def load_dualchronos_modules(repo_path: Path):
    repo_str = str(repo_path)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from xclt.evaluation.metrics import compute_metrics
    from xclt.models.dual_t5 import DualT5DecoderBlock
    from xclt.models.dualchronos import DualChronosPipeline
    from xclt.models.utils import (
        AttentionRatioCallback,
        StagedCustomTrainer,
        dual_text_timeseries_collator,
        format_params,
    )

    return {
        "AttentionRatioCallback": AttentionRatioCallback,
        "DualChronosPipeline": DualChronosPipeline,
        "DualT5DecoderBlock": DualT5DecoderBlock,
        "StagedCustomTrainer": StagedCustomTrainer,
        "compute_metrics": compute_metrics,
        "dual_text_timeseries_collator": dual_text_timeseries_collator,
        "format_params": format_params,
    }


def freeze_and_unfreeze(
    model: torch.nn.Module,
    dual_block_cls: type,
    last_n_backbone: int,
    last_n_text: int,
) -> list[Any]:
    for param in model.parameters():
        param.requires_grad = False

    for block in model.model.decoder.block:
        if isinstance(block, dual_block_cls):
            for parameter in block.layer[2].EncDecAttention.parameters():
                parameter.requires_grad = True
            for parameter in block.layer[2].layer_norm.parameters():
                parameter.requires_grad = True
            for parameter in block.layer[3].parameters():
                parameter.requires_grad = True

    decoder_blocks = list(model.model.decoder.block)
    if last_n_backbone:
        if last_n_backbone == -1:
            selected_blocks = decoder_blocks
        else:
            selected_blocks = decoder_blocks[-last_n_backbone:]
        for layer in selected_blocks:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    layer_ids = set()
    unfrozen_text_layers: list[Any] = []
    if last_n_text:
        for name, _parameter in model.named_parameters():
            if "text_encoder" not in name or ".layers." not in name:
                continue
            try:
                layer_id = int(name.split(".layers.")[1].split(".")[0])
            except (IndexError, ValueError):
                continue
            layer_ids.add(layer_id)

        if last_n_text == -1 or not layer_ids:
            for name, parameter in model.named_parameters():
                if "text_encoder" in name:
                    parameter.requires_grad = True
            unfrozen_text_layers = ["all"]
        else:
            target_ids = set(sorted(layer_ids)[-last_n_text:])
            for name, parameter in model.named_parameters():
                if "text_encoder" not in name:
                    continue
                if ".layers." in name:
                    try:
                        layer_id = int(name.split(".layers.")[1].split(".")[0])
                    except (IndexError, ValueError):
                        continue
                    if layer_id in target_ids:
                        parameter.requires_grad = True
                elif any(token in name for token in (".ln_f", ".final_layernorm")):
                    parameter.requires_grad = True
            unfrozen_text_layers = sorted(target_ids)

    return unfrozen_text_layers


def resolve_stage_defaults(stage: str) -> dict[str, Any]:
    defaults = {
        "1": {
            "desc": "adapters_only",
            "learning_rate": 1e-4,
            "ffn_lr_multiplier": 0.01,
            "text_lr_multiplier": 0.0,
            "unfreeze_last_n_blocks": 0,
            "unfreeze_text_last_n": 0,
        },
        "2": {
            "desc": "progressive_unfreeze",
            "learning_rate": 8e-5,
            "ffn_lr_multiplier": 1.0,
            "text_lr_multiplier": 0.0,
            "unfreeze_last_n_blocks": 2,
            "unfreeze_text_last_n": 0,
        },
        "3": {
            "desc": "fine_polish",
            "learning_rate": 5e-5,
            "ffn_lr_multiplier": 1.0,
            "text_lr_multiplier": 0.5,
            "unfreeze_last_n_blocks": 2,
            "unfreeze_text_last_n": 4,
        },
    }
    return defaults[stage]


def compute_parameter_stats(model: torch.nn.Module, format_params) -> dict[str, Any]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    trainable_layers = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parts = name.split(".")
        layer_name = ".".join(parts[:4]) if len(parts) >= 4 else name
        if layer_name not in trainable_layers:
            trainable_layers.append(layer_name)
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_parameters_formatted": format_params(total_params),
        "trainable_parameters_formatted": format_params(trainable_params),
        "trainable_layers": trainable_layers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DualChronos on MM-TSFlib")
    parser.add_argument(
        "--output_root",
        type=str,
        default="/starcaster/data/vincent_data/mmtsflib_finetune_runs",
        help="Root directory where fine-tuning artifacts will be written.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/home/toolkit/MM-TSFlib/data",
        help="MM-TSFlib data root.",
    )
    parser.add_argument(
        "--dualchronos_repo_path",
        type=str,
        default="/home/toolkit/research-xc-llm-time",
        help="Local research-xc-llm-time checkout.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Initial DualChronos checkpoint directory.",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Optional subset of domains to fine-tune on.",
    )
    parser.add_argument(
        "--text_len",
        type=int,
        default=4,
        help="MM-TSFlib text column suffix, e.g. Final_Search_4.",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "3"],
        default="1",
        help="Training stage following the original research repo convention.",
    )
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--train_per_task_cap", type=int, default=None)
    parser.add_argument("--val_per_task_cap", type=int, default=128)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ffn_lr_multiplier", type=float, default=None)
    parser.add_argument("--text_lr_multiplier", type=float, default=None)
    parser.add_argument("--unfreeze_last_n_blocks", type=int, default=None)
    parser.add_argument("--unfreeze_text_last_n", type=int, default=None)
    parser.add_argument(
        "--prompt_type",
        type=str,
        default="",
        help="Optional prompt type override. Defaults to the original checkpoint setting.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional suffix to make run directories easier to identify.",
    )
    parser.add_argument(
        "--export_split_windows",
        action="store_true",
        help="Export raw train/val windows as JSONL before training.",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=3,
        help="Maximum number of live Trainer checkpoints before cleanup.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    repo_path = Path(args.dualchronos_repo_path).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    run_config_path = checkpoint_path.parent / "run_config.json"
    if not run_config_path.exists():
        raise FileNotFoundError(f"Checkpoint metadata missing: {run_config_path}")
    with run_config_path.open("r") as handle:
        base_run_config = json.load(handle)

    modules = load_dualchronos_modules(repo_path)
    stage_defaults = resolve_stage_defaults(args.stage)
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else stage_defaults["learning_rate"]
    )
    ffn_lr_multiplier = (
        args.ffn_lr_multiplier
        if args.ffn_lr_multiplier is not None
        else stage_defaults["ffn_lr_multiplier"]
    )
    text_lr_multiplier = (
        args.text_lr_multiplier
        if args.text_lr_multiplier is not None
        else stage_defaults["text_lr_multiplier"]
    )
    unfreeze_last_n_blocks = (
        args.unfreeze_last_n_blocks
        if args.unfreeze_last_n_blocks is not None
        else stage_defaults["unfreeze_last_n_blocks"]
    )
    unfreeze_text_last_n = (
        args.unfreeze_text_last_n
        if args.unfreeze_text_last_n is not None
        else stage_defaults["unfreeze_text_last_n"]
    )

    specs = build_task_specs(
        data_root=Path(args.data_root).expanduser().resolve(),
        text_len=args.text_len,
        domains=args.domains,
    )
    train_task_datasets = [MMTSFlibTaskDataset(spec, split="train") for spec in specs]
    val_task_datasets = [MMTSFlibTaskDataset(spec, split="val") for spec in specs]
    raw_train_dataset = ConcatWindowDataset(train_task_datasets)
    raw_val_dataset = ConcatWindowDataset(val_task_datasets)
    train_dataset = BalancedTaskDataset(
        train_task_datasets,
        seed=args.seed,
        per_task_cap=args.train_per_task_cap,
        repeat_to_max=True,
    )
    val_dataset = BalancedTaskDataset(
        val_task_datasets,
        seed=args.seed + 1,
        per_task_cap=args.val_per_task_cap,
        repeat_to_max=False,
    )

    domains_tag = "all_domains" if not args.domains else "_".join(args.domains)
    run_name = f"dc_mmtsflib_s{args.stage}_{stage_defaults['desc']}_{domains_tag}"
    if args.tag:
        run_name = f"{run_name}_{args.tag}"
    run_dir = Path(args.output_root).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run directory: %s", run_dir)

    manifest = {
        "domains": sorted({spec.domain for spec in specs}),
        "checkpoint_path": str(checkpoint_path),
        "stage": args.stage,
        "stage_desc": stage_defaults["desc"],
        "base_run_config_path": str(run_config_path),
        "train_tasks": summarize_task_datasets(train_task_datasets),
        "val_tasks": summarize_task_datasets(val_task_datasets),
        "raw_train_count": len(raw_train_dataset),
        "raw_val_count": len(raw_val_dataset),
        "balanced_train_count": len(train_dataset),
        "balanced_val_count": len(val_dataset),
        "val_per_task_cap": args.val_per_task_cap,
        "train_per_task_cap": args.train_per_task_cap,
    }
    with (run_dir / "dataset_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)

    if args.export_split_windows:
        logger.info("Exporting raw train/val windows to JSONL")
        export_windows_jsonl(run_dir / "train_windows.jsonl", raw_train_dataset)
        export_windows_jsonl(run_dir / "val_windows.jsonl", raw_val_dataset)

    prompt_type = args.prompt_type or base_run_config.get("prompt_type", "structured")
    chronos_path = base_run_config.get(
        "chronos_path",
        f"amazon/chronos-t5-{base_run_config.get('chronos_model_size', 'large')}",
    )
    text_encoder_path = base_run_config["text_encoder_path"]
    dual_block_placement = base_run_config["dual_block_placement"]
    text_encoder_layer_index = base_run_config.get("text_encoder_layer_index", -2)

    dual_pipeline = modules["DualChronosPipeline"].from_pretrained(
        chronos_path,
        text_encoder_path=text_encoder_path,
        dual_block_placement=dual_block_placement,
        text_encoder_layer_index=text_encoder_layer_index,
        checkpoint_path=str(checkpoint_path),
        device_map="cuda",
        torch_dtype=torch.bfloat16,
    )
    model = dual_pipeline.model

    unfrozen_text_layers = freeze_and_unfreeze(
        model=model,
        dual_block_cls=modules["DualT5DecoderBlock"],
        last_n_backbone=unfreeze_last_n_blocks,
        last_n_text=unfreeze_text_last_n,
    )
    parameter_stats = compute_parameter_stats(model, modules["format_params"])

    run_metadata = {
        "seed": args.seed,
        "prompt_type": prompt_type,
        "chronos_path": chronos_path,
        "text_encoder_path": text_encoder_path,
        "dual_block_placement": dual_block_placement,
        "text_encoder_layer_index": text_encoder_layer_index,
        "learning_rate": learning_rate,
        "ffn_lr_multiplier": ffn_lr_multiplier,
        "text_lr_multiplier": text_lr_multiplier,
        "unfreeze_last_n_blocks": unfreeze_last_n_blocks,
        "unfreeze_text_last_n": unfreeze_text_last_n,
        "unfrozen_text_layers": unfrozen_text_layers,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_steps": args.max_steps,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "dataloader_num_workers": args.dataloader_num_workers,
        "parameter_stats": parameter_stats,
    }
    with (run_dir / "run_config.json").open("w") as handle:
        json.dump(run_metadata, handle, indent=2)

    logger.info(
        "Trainable parameters: %s / %s",
        parameter_stats["trainable_parameters_formatted"],
        parameter_stats["total_parameters_formatted"],
    )

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        optim="adamw_torch_fused",
        max_grad_norm=args.max_grad_norm,
        logging_dir=str(run_dir / "logs"),
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        report_to=[],
        max_steps=args.max_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        load_best_model_at_end=True,
        greater_is_better=False,
        metric_for_best_model="eval_crps",
        bf16=True,
        ddp_find_unused_parameters=False,
    )

    data_collator = partial(
        modules["dual_text_timeseries_collator"],
        num_tokenizer=dual_pipeline.tokenizer,
        text_tokenizer=dual_pipeline.text_tokenizer,
        prompt=prompt_type,
    )

    trainer = modules["StagedCustomTrainer"](
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=partial(
            modules["compute_metrics"], tokenizer=dual_pipeline.tokenizer
        ),
        ffn_lr_multiplier=ffn_lr_multiplier,
        text_lr_multiplier=text_lr_multiplier,
        callbacks=[modules["AttentionRatioCallback"]()],
    )

    logger.info("Starting training")
    trainer.train()

    with (run_dir / "trainer_log_history.json").open("w") as handle:
        json.dump(trainer.state.log_history, handle, indent=2)

    eval_rows = [row for row in trainer.state.log_history if "eval_crps" in row]
    if eval_rows:
        best_metrics = min(eval_rows, key=lambda row: row["eval_crps"])
        with (run_dir / "best_val_metrics.json").open("w") as handle:
            json.dump(best_metrics, handle, indent=2)

    final_checkpoint_path = get_last_checkpoint(str(run_dir))
    best_checkpoint_path = trainer.state.best_model_checkpoint
    best_is_final = bool(
        final_checkpoint_path
        and best_checkpoint_path
        and Path(final_checkpoint_path).resolve() == Path(best_checkpoint_path).resolve()
    )

    if final_checkpoint_path:
        final_target = run_dir / "final-checkpoint"
        if final_target.exists():
            shutil.rmtree(final_target)
        shutil.move(final_checkpoint_path, final_target)
    else:
        final_target = None

    best_target = run_dir / "best-checkpoint"
    if best_checkpoint_path:
        if best_target.is_symlink() or best_target.exists():
            if best_target.is_symlink() or best_target.is_file():
                best_target.unlink()
            else:
                shutil.rmtree(best_target)
        if best_is_final and final_target:
            os.symlink(final_target.name, best_target, target_is_directory=True)
        else:
            shutil.move(best_checkpoint_path, best_target)

    for child in run_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            shutil.rmtree(child)

    summary = {
        "run_dir": str(run_dir),
        "best_metric": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        "final_checkpoint": str(final_target) if final_target else None,
        "best_checkpoint": str(best_target) if best_target.exists() else None,
    }
    with (run_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    logger.info("Finished training: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
