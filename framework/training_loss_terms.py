from typing import Any

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class MaskedAbsoluteErrorLoss(keras.losses.Loss):
    def call(
        self, true_image_and_mask: keras.KerasTensor, predicted_image: keras.KerasTensor
    ) -> keras.KerasTensor:
        true_image = true_image_and_mask[..., :1]
        missing_mask = true_image_and_mask[..., 1:]
        absolute_errors = ops.abs(predicted_image - true_image) * missing_mask
        number_of_missing_pixels = ops.maximum(ops.sum(missing_mask, axis=(1, 2, 3)), 1.0)
        return ops.sum(absolute_errors, axis=(1, 2, 3)) / number_of_missing_pixels


LOSS_TERM_CLASSES: dict[str, type[keras.losses.Loss]] = {
    "masked_absolute_error": MaskedAbsoluteErrorLoss,
}


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class TrainingLossCombiner(keras.losses.Loss):
    def __init__(self, loss_weights: dict[str, float], **loss_settings: Any) -> None:
        super().__init__(**loss_settings)
        unknown_names = sorted(set(loss_weights) - set(LOSS_TERM_CLASSES))
        if unknown_names or not loss_weights:
            raise ValueError(
                f"The loss needs terms from {sorted(LOSS_TERM_CLASSES)}; unknown: {unknown_names}."
            )
        if any(type(weight) not in (int, float) or weight <= 0 for weight in loss_weights.values()):
            raise ValueError("Every loss weight must be a positive number.")
        self.loss_weights: dict[str, float] = dict(loss_weights)
        self.loss_terms: dict[str, keras.losses.Loss] = {
            term_name: LOSS_TERM_CLASSES[term_name]() for term_name in loss_weights
        }

    def call(
        self, true_image_and_mask: keras.KerasTensor, predicted_image: keras.KerasTensor
    ) -> keras.KerasTensor:
        return sum(
            self.loss_weights[term_name] * loss_term.call(true_image_and_mask, predicted_image)
            for term_name, loss_term in self.loss_terms.items()
        )

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "loss_weights": self.loss_weights}


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class LossTermMetric(keras.metrics.Mean):
    def __init__(self, loss_term_name: str, **metric_settings: Any) -> None:
        super().__init__(**{"name": loss_term_name, **metric_settings})
        self.loss_term_name: str = loss_term_name
        self.loss_term: keras.losses.Loss = LOSS_TERM_CLASSES[loss_term_name]()

    def update_state(
        self,
        true_image_and_mask: keras.KerasTensor,
        predicted_image: keras.KerasTensor,
        sample_weight: keras.KerasTensor | None = None,
    ) -> None:
        super().update_state(
            self.loss_term.call(true_image_and_mask, predicted_image), sample_weight
        )

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "loss_term_name": self.loss_term_name}
