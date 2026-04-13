from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn


class Model(nn.Module):
    """Inference-only Chronos wrapper for MM-TSFlib test evaluation."""

    def __init__(self, configs):
        super().__init__()
        self.args = configs
        self.model_id = configs.chronos_model_id or (
            f"amazon/chronos-t5-{configs.chronos_model_size}"
        )
        self.model_size = configs.chronos_model_size
        self.num_samples = int(configs.chronos_num_samples)
        self.reduction = configs.chronos_reduction
        self.limit_prediction_length = bool(configs.chronos_limit_prediction_length)
        self.dtype_name = configs.chronos_torch_dtype

        self.pipeline = None
        self.runtime_model = None

    def _resolve_dtype(self, target_device: torch.device) -> torch.dtype:
        if target_device.type == "cpu":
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
                "Unsupported `chronos_torch_dtype`. "
                "Expected one of: bfloat16, float16, float32."
            ) from exc

    @staticmethod
    def _resolve_device(target_device: Any = None) -> torch.device:
        if isinstance(target_device, torch.device):
            return target_device
        if isinstance(target_device, str):
            return torch.device(target_device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _ensure_pipeline(self, target_device: Any = None) -> None:
        if self.pipeline is not None:
            return

        from chronos import BaseChronosPipeline

        device = self._resolve_device(target_device)
        dtype = self._resolve_dtype(device)

        self.pipeline = BaseChronosPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        )
        self.pipeline.model.to(device=device, dtype=dtype)
        self.runtime_model = self.pipeline.model

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "Chronos MM-TSFlib integration is inference-only. "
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

    def _reduce_samples(self, samples: torch.Tensor) -> torch.Tensor:
        if self.reduction == "median":
            return samples.median(dim=0).values
        if self.reduction == "mean":
            return samples.mean(dim=0)
        raise ValueError(
            "Unsupported `chronos_reduction`. Expected one of: median, mean."
        )

    def predict_batch(
        self,
        batch_x: torch.Tensor,
        batch_text: Any = None,
        batch_x_timestamps: Optional[torch.Tensor] = None,
        batch_y_timestamps: Optional[torch.Tensor] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_pipeline(self.runtime_model.device if self.runtime_model else None)

        batch_x_cpu = batch_x.detach().cpu().numpy()
        batch_y_ts_cpu = None
        if batch_y_timestamps is not None:
            batch_y_ts_cpu = batch_y_timestamps.detach().cpu().numpy()

        point_predictions = []
        sample_predictions = []

        for idx, context in enumerate(batch_x_cpu):
            context_tensor = torch.tensor(
                np.asarray(context).reshape(-1), dtype=torch.float32
            )
            prediction_length = self.args.pred_len
            if batch_y_ts_cpu is not None:
                prediction_length = len(np.asarray(batch_y_ts_cpu[idx]).reshape(-1))

            samples = self.pipeline.predict(
                context=context_tensor,
                prediction_length=prediction_length,
                num_samples=self.num_samples,
                limit_prediction_length=self.limit_prediction_length,
            )

            samples = samples.detach().cpu()
            if samples.ndim == 3 and samples.shape[0] == 1:
                samples = samples[0]
            elif samples.ndim == 1:
                samples = samples.unsqueeze(0)
            elif samples.ndim != 2:
                raise ValueError(
                    f"Unexpected Chronos sample shape: {tuple(samples.shape)}"
                )

            point_predictions.append(self._reduce_samples(samples).unsqueeze(-1))
            sample_predictions.append(samples.unsqueeze(-1))

        return (
            torch.stack(point_predictions).numpy(),
            torch.stack(sample_predictions).numpy(),
        )

    def export_metadata(self) -> dict[str, Any]:
        return {
            "chronos_model_id": self.model_id,
            "chronos_model_size": self.model_size,
            "chronos_num_samples": self.num_samples,
            "chronos_reduction": self.reduction,
            "chronos_limit_prediction_length": self.limit_prediction_length,
            "chronos_torch_dtype": self.dtype_name,
        }
