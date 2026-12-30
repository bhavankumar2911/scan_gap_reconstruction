import csv
import logging
from dataclasses import fields
from pathlib import Path
from typing import Any

import keras
import numpy

from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.reconstruction_metric_calculator import ReconstructionMetrics
from framework.trainable_image_reconstructor import TrainableImageReconstructor

logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


TRAINING_SET_NAME: str = "train"
VALIDATION_SET_NAME: str = "validation"
METRIC_NAMES: tuple[str, ...] = tuple(field.name for field in fields(ReconstructionMetrics))
SELECTION_SCORE_NAME: str = f"{VALIDATION_SET_NAME}_peak_signal_to_noise_ratio"


class TrainingAndValidationMetricsCallback(keras.callbacks.Callback):
    def __init__(
        self,
        reconstructor: TrainableImageReconstructor,
        training_evaluator: MaskedImageEvaluator,
        validation_evaluator: MaskedImageEvaluator,
    ) -> None:
        super().__init__()
        self.reconstructor: TrainableImageReconstructor = reconstructor
        self.evaluators: dict[str, MaskedImageEvaluator] = {
            TRAINING_SET_NAME: training_evaluator,
            VALIDATION_SET_NAME: validation_evaluator,
        }

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs.update(self.calculate_metrics_of_both_sets())

    def calculate_metrics_of_both_sets(self) -> dict[str, float]:
        average_metrics: dict[str, float] = {}
        for set_name, evaluator in self.evaluators.items():
            evaluations = evaluator.evaluate(self.reconstructor)
            for metric_name in METRIC_NAMES:
                average_metrics[f"{set_name}_{metric_name}"] = float(
                    numpy.mean(
                        [getattr(evaluation.metrics, metric_name) for evaluation in evaluations]
                    )
                )
        return average_metrics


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
        if logs[SELECTION_SCORE_NAME] > self.score_to_beat:
            self.score_to_beat = logs[SELECTION_SCORE_NAME]
            self.reconstructor.save_best_model(self.best_model_path)


class TrainingHistoryCallback(keras.callbacks.Callback):
    def __init__(self, training_history_path: Path, loss_term_names: list[str]) -> None:
        super().__init__()
        self.training_history_path: Path = training_history_path
        self.column_names: list[str] = [
            "epoch",
            "loss",
            *loss_term_names,
            *(
                f"{set_name}_{metric_name}"
                for set_name in (TRAINING_SET_NAME, VALIDATION_SET_NAME)
                for metric_name in METRIC_NAMES
            ),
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
        self.log_epoch(epoch + 1, logs)

    def log_epoch(self, epoch_number: int, values: dict[str, Any]) -> None:
        metric_names = {
            set_name: [f"{set_name}_{metric_name}" for metric_name in METRIC_NAMES]
            for set_name in (TRAINING_SET_NAME, VALIDATION_SET_NAME)
        }
        training_step_names = [
            name for name in values if name not in sum(metric_names.values(), start=[])
        ]
        if training_step_names:
            self._log_values(epoch_number, "training step", training_step_names, values)
        for set_name, names in metric_names.items():
            self._log_values(epoch_number, set_name, names, values)

    @staticmethod
    def _log_values(
        epoch_number: int, title: str, names: list[str], values: dict[str, Any]
    ) -> None:
        listed_values = ", ".join(
            f"{name.removeprefix(f'{title}_')} {values[name]:.5g}" for name in names
        )
        logger.info("Epoch %d %s: %s", epoch_number, title, listed_values)
