from functools import lru_cache
from typing import Any

import keras
import numpy
from keras import ops
from numpy.typing import NDArray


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


def complete_with_measured_pixels(
    true_image_and_mask: keras.KerasTensor, predicted_image: keras.KerasTensor
) -> keras.KerasTensor:
    true_image = true_image_and_mask[..., :1]
    missing_mask = true_image_and_mask[..., 1:]
    return missing_mask * predicted_image + (1.0 - missing_mask) * true_image


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class MaskedGradientDifferenceLoss(keras.losses.Loss):
    def call(
        self, true_image_and_mask: keras.KerasTensor, predicted_image: keras.KerasTensor
    ) -> keras.KerasTensor:
        errors = (
            complete_with_measured_pixels(true_image_and_mask, predicted_image)
            - true_image_and_mask[..., :1]
        )
        missing_mask = true_image_and_mask[..., 1:]
        row_differences = ops.abs(errors[:, 1:] - errors[:, :-1])
        column_differences = ops.abs(errors[:, :, 1:] - errors[:, :, :-1])
        row_mask = ops.maximum(missing_mask[:, 1:], missing_mask[:, :-1])
        column_mask = ops.maximum(missing_mask[:, :, 1:], missing_mask[:, :, :-1])
        return self._average(row_differences, row_mask) + self._average(
            column_differences, column_mask
        )

    @staticmethod
    def _average(differences: keras.KerasTensor, mask: keras.KerasTensor) -> keras.KerasTensor:
        number_of_differences = ops.maximum(ops.sum(mask, axis=(1, 2, 3)), 1.0)
        return ops.sum(differences * mask, axis=(1, 2, 3)) / number_of_differences


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class LogarithmicPowerSpectrumLoss(keras.losses.Loss):
    SMALLEST_SPECTRAL_POWER: float = 1e-8

    def call(
        self, true_image_and_mask: keras.KerasTensor, predicted_image: keras.KerasTensor
    ) -> keras.KerasTensor:
        completed_image = complete_with_measured_pixels(true_image_and_mask, predicted_image)
        spectrum_differences = self._calculate_logarithmic_radial_spectrum(
            completed_image[..., 0]
        ) - self._calculate_logarithmic_radial_spectrum(true_image_and_mask[..., 0])
        return ops.mean(ops.abs(spectrum_differences), axis=1)

    def _calculate_logarithmic_radial_spectrum(
        self, images: keras.KerasTensor
    ) -> keras.KerasTensor:
        _, number_of_rows, number_of_columns = ops.shape(images)
        edge_fading = ops.convert_to_tensor(
            numpy.outer(numpy.hanning(number_of_rows), numpy.hanning(number_of_columns)),
            dtype="float32",
        )
        centred_images = (images - ops.mean(images, axis=(1, 2), keepdims=True)) * edge_fading
        real_part, imaginary_part = ops.fft2((centred_images, ops.zeros_like(centred_images)))
        number_of_pixels = number_of_rows * number_of_columns
        power = (real_part**2 + imaginary_part**2) / number_of_pixels
        ring_averages = ops.convert_to_tensor(
            self._make_ring_averages(number_of_rows, number_of_columns)
        )
        ring_power = ops.matmul(ops.reshape(power, (-1, number_of_pixels)), ring_averages)
        return ops.log10(ring_power + self.SMALLEST_SPECTRAL_POWER)

    @staticmethod
    @lru_cache(maxsize=4)
    def _make_ring_averages(
        number_of_rows: int, number_of_columns: int
    ) -> NDArray[numpy.float32]:
        frequencies = numpy.hypot(
            numpy.fft.fftfreq(number_of_rows)[:, numpy.newaxis],
            numpy.fft.fftfreq(number_of_columns)[numpy.newaxis, :],
        )
        number_of_rings = min(number_of_rows, number_of_columns) // 2
        ring_indices = numpy.floor(frequencies * 2 * number_of_rings).astype(numpy.int64)
        is_in_ring = ring_indices.reshape(-1, 1) == numpy.arange(number_of_rings)
        return (is_in_ring / is_in_ring.sum(axis=0)).astype(numpy.float32)


LOSS_TERM_CLASSES: dict[str, type[keras.losses.Loss]] = {
    "masked_absolute_error": MaskedAbsoluteErrorLoss,
    "masked_gradient_difference": MaskedGradientDifferenceLoss,
    "logarithmic_power_spectrum": LogarithmicPowerSpectrumLoss,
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
