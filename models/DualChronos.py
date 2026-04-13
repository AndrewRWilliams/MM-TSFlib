import ast
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class Model(nn.Module):
    """Inference-only DualChronos wrapper for MM-TSFlib test evaluation."""

    def __init__(self, configs):
        super().__init__()
        self.args = configs
        self.checkpoint_path = Path(configs.dualchronos_checkpoint_path).expanduser()
        self.repo_path = Path(configs.dualchronos_repo_path).expanduser()
        self.chronos_model_size = configs.dualchronos_chronos_model_size
        self.num_samples = int(configs.dualchronos_num_samples)
        self.reduction = configs.dualchronos_reduction
        self.limit_prediction_length = bool(configs.dualchronos_limit_prediction_length)
        self.prompt_type_override = configs.dualchronos_prompt_type or None
        self.dtype_name = configs.dualchronos_torch_dtype

        if not str(self.checkpoint_path):
            raise ValueError(
                "`dualchronos_checkpoint_path` must be provided when using DualChronos."
            )

        self.pipeline = None
        self.runtime_model = None
        self.prompt_registry = None
        self.prompt_type = None
        self.run_config = self._load_run_config()

    def _load_run_config(self) -> dict[str, Any]:
        config_path = self.checkpoint_path.parent / "run_config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"DualChronos checkpoint metadata not found: {config_path}"
            )
        with config_path.open("r") as f:
            return json.load(f)

    def _resolve_dtype(self, device_map: str) -> torch.dtype:
        if device_map == "cpu":
            return torch.float32

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        try:
            return dtype_map[self.dtype_name]
        except KeyError as exc:
            raise ValueError(
                "Unsupported `dualchronos_torch_dtype`. "
                "Expected one of: bfloat16, float16, float32."
            ) from exc

    def _ensure_pipeline(self, target_device: Any = None) -> None:
        if self.pipeline is not None:
            return

        if not self.repo_path.exists():
            raise FileNotFoundError(
                f"DualChronos source repo not found at {self.repo_path}"
            )

        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from xclt.models.dualchronos import DualChronosPipeline

        prompts_path = self.repo_path / "xclt" / "data" / "prompts.py"
        spec = importlib.util.spec_from_file_location(
            "xclt_data_prompts_direct", prompts_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load DualChronos prompts from {prompts_path}")
        prompts_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompts_module)
        PROMPTS = prompts_module.PROMPTS

        device_map = "cpu"
        if isinstance(target_device, torch.device):
            if target_device.type == "cuda":
                device_map = "cuda"
        elif isinstance(target_device, str) and target_device.startswith("cuda"):
            device_map = "cuda"
        elif torch.cuda.is_available():
            device_map = "cuda"

        dtype = self._resolve_dtype(device_map)
        prompt_type = self.prompt_type_override or self.run_config.get(
            "prompt_type", "structured"
        )

        pipeline_kwargs = {
            "text_encoder_path": self.run_config["text_encoder_path"],
            "dual_block_placement": self.run_config["dual_block_placement"],
            "checkpoint_path": str(self.checkpoint_path),
            "device_map": device_map,
            "torch_dtype": dtype,
        }
        if self.run_config.get("text_encoder_layer_index") is not None:
            pipeline_kwargs["text_encoder_layer_index"] = self.run_config[
                "text_encoder_layer_index"
            ]

        self.pipeline = DualChronosPipeline.from_pretrained(
            f"amazon/chronos-t5-{self.chronos_model_size}",
            **pipeline_kwargs,
        )
        self.runtime_model = self.pipeline.model
        self.prompt_registry = PROMPTS
        self.prompt_type = prompt_type

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "DualChronos MM-TSFlib integration is inference-only. "
            "Use `predict_batch(...)` from the test pipeline."
        )

    def float(self):
        return self

    def to(self, *args, **kwargs):
        target_device = kwargs.get("device")
        if target_device is None and args:
            target_device = args[0]
        self._ensure_pipeline(target_device)
        return self

    @staticmethod
    def _normalize_text_context(raw_text: Any) -> str:
        if isinstance(raw_text, np.ndarray):
            if raw_text.size == 1:
                return Model._normalize_text_context(raw_text.reshape(-1)[0])
            return "\n".join(Model._normalize_text_context(item) for item in raw_text)

        if isinstance(raw_text, (list, tuple)):
            if not raw_text:
                return ""
            return Model._normalize_text_context(raw_text[0])

        if isinstance(raw_text, bytes):
            raw_text = raw_text.decode("utf-8")

        if raw_text is None:
            return ""

        if not isinstance(raw_text, str):
            raw_text = str(raw_text)

        text = raw_text.strip()
        if not text:
            return ""

        if text[:1] in "[(":
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                parsed = None
            if parsed is not None:
                return Model._normalize_text_context(parsed)

        return text

    @staticmethod
    def _timestamps_from_ns(values: Any) -> pd.DatetimeIndex:
        arr = np.asarray(values, dtype=np.int64).reshape(-1)
        return pd.to_datetime(arr, unit="ns")

    def _format_prompt(self, past_timestamps, future_timestamps):
        if self.prompt_registry is None:
            raise RuntimeError("DualChronos prompt registry is not initialized.")
        try:
            prompt_fn = self.prompt_registry[self.prompt_type]
        except KeyError as exc:
            raise ValueError(f"Unknown DualChronos prompt type: {self.prompt_type}") from exc
        return partial(
            prompt_fn,
            past_timestamps=past_timestamps,
            future_timestamps=future_timestamps,
        )

    def _reduce_samples(self, samples: torch.Tensor) -> torch.Tensor:
        if self.reduction == "median":
            return samples.median(dim=0).values
        if self.reduction == "mean":
            return samples.mean(dim=0)
        raise ValueError(
            "Unsupported `dualchronos_reduction`. Expected one of: median, mean."
        )

    def predict_batch(
        self,
        batch_x: torch.Tensor,
        batch_text: Any,
        batch_x_timestamps: torch.Tensor,
        batch_y_timestamps: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_pipeline(self.runtime_model.device if self.runtime_model else None)

        batch_x_cpu = batch_x.detach().cpu().numpy()
        batch_x_ts_cpu = batch_x_timestamps.detach().cpu().numpy()
        batch_y_ts_cpu = batch_y_timestamps.detach().cpu().numpy()

        point_predictions = []
        sample_predictions = []

        for context, raw_text, past_ns, future_ns in zip(
            batch_x_cpu, batch_text, batch_x_ts_cpu, batch_y_ts_cpu
        ):
            context_tensor = torch.tensor(
                np.asarray(context).reshape(-1), dtype=torch.float32
            )
            text_context = self._normalize_text_context(raw_text)
            past_timestamps = self._timestamps_from_ns(past_ns)
            future_timestamps = self._timestamps_from_ns(future_ns)

            samples = self.pipeline.predict(
                context=context_tensor,
                text_context=text_context,
                prediction_length=len(future_timestamps),
                num_samples=self.num_samples,
                limit_prediction_length=self.limit_prediction_length,
                format_prompt=self._format_prompt(
                    past_timestamps=past_timestamps,
                    future_timestamps=future_timestamps,
                ),
            )

            samples = samples.detach().cpu()
            if samples.ndim == 3 and samples.shape[0] == 1:
                samples = samples[0]
            elif samples.ndim == 1:
                samples = samples.unsqueeze(0)
            elif samples.ndim != 2:
                raise ValueError(
                    f"Unexpected DualChronos sample shape: {tuple(samples.shape)}"
                )

            point_predictions.append(self._reduce_samples(samples).unsqueeze(-1))
            sample_predictions.append(samples.unsqueeze(-1))

        return (
            torch.stack(point_predictions).numpy(),
            torch.stack(sample_predictions).numpy(),
        )

    def export_metadata(self) -> dict[str, Any]:
        return {
            "dualchronos_checkpoint_path": str(self.checkpoint_path),
            "dualchronos_repo_path": str(self.repo_path),
            "dualchronos_chronos_model_size": self.chronos_model_size,
            "dualchronos_num_samples": self.num_samples,
            "dualchronos_reduction": self.reduction,
            "dualchronos_prompt_type": self.prompt_type_override
            or self.run_config.get("prompt_type", "structured"),
            "dualchronos_limit_prediction_length": self.limit_prediction_length,
            "dualchronos_torch_dtype": self.dtype_name,
        }
