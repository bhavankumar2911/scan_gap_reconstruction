import csv
import logging
from pathlib import Path
from typing import Any

import keras
import numpy

from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.trainable_image_reconstructor import TrainableImageReconstructor

logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


class SelectionPeakSignalToNoiseRatioCallback(keras.callbacks.Callback):
    def __init__(
        self, reconstructor: TrainableImageReconstructor, selection_evaluator: MaskedImageEvaluator
    ) -> None:
        super().__init__()
        self.reconstructor: TrainableImageReconstructor = reconstructor
        self.selection_evaluator: MaskedImageEvaluator = selection_evaluator

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        metrics = [
            evaluation.metrics for evaluation in self.selection_evaluator.evaluate(self.reconstructor)
        ]
        logs["selection_psnr"] = float(
            numpy.mean([image_metrics.peak_signal_to_noise_ratio for image_metrics in metrics])
        )
        logs["selection_spectrum_error"] = float(
            numpy.mean([image_metrics.logarithmic_power_spectrum_error for image_metrics in metrics])
        )


class TrainingHistoryCallback(keras.callbacks.Callback):
    def __init__(self, training_history_path: Path) -> None:
        super().__init__()
        self.training_history_path: Path = training_history_path

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        row = {"epoch": epoch + 1, **{name: float(value) for name, value in logs.items()}}
        is_first_row = not self.training_history_path.exists()
        with self.training_history_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if is_first_row:
                writer.writeheader()
            writer.writerow(row)


class EpochLoggingCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        values = ", ".join(f"{name} {value:.5g}" for name, value in logs.items())
        logger.info("Epoch %d: %s", epoch + 1, values)
