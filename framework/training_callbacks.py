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
        logs.update(self.calculate_selection_scores())

    def calculate_selection_scores(self) -> dict[str, float]:
        metrics = [
            evaluation.metrics for evaluation in self.selection_evaluator.evaluate(self.reconstructor)
        ]
        return {
            "selection_psnr": float(
                numpy.mean([image_metrics.peak_signal_to_noise_ratio for image_metrics in metrics])
            ),
            "selection_spectrum_error": float(
                numpy.mean(
                    [image_metrics.logarithmic_power_spectrum_error for image_metrics in metrics]
                )
            ),
        }


class BestModelSavingCallback(keras.callbacks.Callback):
    def __init__(
        self,
        reconstructor: TrainableImageReconstructor,
        best_model_path: Path,
        score_to_beat: float,
    ) -> None:
        super().__init__()
        self.reconstructor: TrainableImageReconstructor = reconstructor
        self.best_model_path: Path = best_model_path
        self.score_to_beat: float = score_to_beat

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if logs["selection_psnr"] > self.score_to_beat:
            self.score_to_beat = logs["selection_psnr"]
            self.reconstructor.save_best_model(self.best_model_path)


class TrainingHistoryCallback(keras.callbacks.Callback):
    def __init__(self, training_history_path: Path, loss_term_names: list[str]) -> None:
        super().__init__()
        self.training_history_path: Path = training_history_path
        self.column_names: list[str] = [
            "epoch",
            "loss",
            *loss_term_names,
            "selection_psnr",
            "selection_spectrum_error",
            "learning_rate",
        ]

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self.write_row(epoch + 1, {name: float(value) for name, value in logs.items()})

    def write_row(self, epoch_number: int, values: dict[str, float]) -> None:
        row = {"epoch": epoch_number, **values}
        is_first_row = not self.training_history_path.exists()
        with self.training_history_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.column_names)
            if is_first_row:
                writer.writeheader()
            writer.writerow(row)


class EpochLoggingCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        values = ", ".join(f"{name} {value:.5g}" for name, value in logs.items())
        logger.info("Epoch %d: %s", epoch + 1, values)
