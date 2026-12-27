from typing import Any

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class ReflectionPadding(keras.layers.Layer):
    def __init__(self, padding_size: int, **layer_settings: Any) -> None:
        super().__init__(**layer_settings)
        self.padding_size: int = padding_size

    def call(self, features: keras.KerasTensor) -> keras.KerasTensor:
        padding = (self.padding_size, self.padding_size)
        return ops.pad(features, ((0, 0), padding, padding, (0, 0)), mode="reflect")

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        batch_size, number_of_rows, number_of_columns, number_of_channels = input_shape
        return (
            batch_size,
            None if number_of_rows is None else number_of_rows + 2 * self.padding_size,
            None if number_of_columns is None else number_of_columns + 2 * self.padding_size,
            number_of_channels,
        )

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "padding_size": self.padding_size}


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class FourierTransform(keras.layers.Layer):
    def call(self, features: keras.KerasTensor) -> keras.KerasTensor:
        _, number_of_rows, number_of_columns, _ = ops.shape(features)
        channels_first_features = ops.transpose(features, (0, 3, 1, 2))
        real_part, imaginary_part = ops.rfft(channels_first_features)
        real_part, imaginary_part = ops.fft(
            (ops.swapaxes(real_part, 2, 3), ops.swapaxes(imaginary_part, 2, 3))
        )
        spectrum = ops.concatenate((real_part, imaginary_part), axis=1)
        return ops.transpose(spectrum, (0, 3, 2, 1)) / (number_of_rows * number_of_columns) ** 0.5

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        batch_size, number_of_rows, number_of_columns, number_of_channels = input_shape
        return (
            batch_size,
            number_of_rows,
            None if number_of_columns is None else number_of_columns // 2 + 1,
            2 * number_of_channels,
        )


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class InverseFourierTransform(keras.layers.Layer):
    def call(
        self, spectrum: keras.KerasTensor, reference_features: keras.KerasTensor
    ) -> keras.KerasTensor:
        _, number_of_rows, number_of_columns, _ = ops.shape(reference_features)
        real_part, imaginary_part = ops.split(ops.transpose(spectrum, (0, 3, 2, 1)), 2, axis=1)
        real_part, negative_imaginary_part = ops.fft((real_part, -imaginary_part))
        features = ops.irfft(
            (ops.swapaxes(real_part, 2, 3), -ops.swapaxes(negative_imaginary_part, 2, 3)),
            fft_length=number_of_columns,
        )
        rescaling = (number_of_columns / number_of_rows) ** 0.5
        return ops.transpose(features, (0, 2, 3, 1)) * rescaling

    def compute_output_shape(
        self,
        spectrum_shape: tuple[int | None, ...],
        reference_features_shape: tuple[int | None, ...],
    ) -> tuple[int | None, ...]:
        return (*reference_features_shape[:3], spectrum_shape[3] // 2)
