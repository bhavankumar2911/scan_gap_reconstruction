from dataclasses import dataclass

import keras

from reconstructors.lama.fourier_layers import (
    FourierTransform,
    InverseFourierTransform,
    ReflectionPadding,
)


@dataclass(frozen=True)
class LocalAndGlobalFeatures:
    local_features: keras.KerasTensor
    global_features: keras.KerasTensor


class FastFourierConvolutionNetworkBuilder:
    NUMBER_OF_INPUT_CHANNELS: int = 2
    NUMBER_OF_DOWNSAMPLING_STEPS: int = 3
    GLOBAL_CHANNEL_SHARE: float = 0.75
    NORMALISATION_MOMENTUM: float = 0.9
    NORMALISATION_EPSILON: float = 1e-5

    def __init__(self, number_of_residual_blocks: int, number_of_base_channels: int) -> None:
        self.number_of_residual_blocks: int = number_of_residual_blocks
        self.number_of_base_channels: int = number_of_base_channels
        number_of_deepest_channels = number_of_base_channels * 2**self.NUMBER_OF_DOWNSAMPLING_STEPS
        self.number_of_global_channels: int = int(
            number_of_deepest_channels * self.GLOBAL_CHANNEL_SHARE
        )
        self.number_of_local_channels: int = (
            number_of_deepest_channels - self.number_of_global_channels
        )

    def build_network(self) -> keras.Model:
        network_input = keras.Input((None, None, self.NUMBER_OF_INPUT_CHANNELS))
        encoded_features = self._encode(network_input)
        for _ in range(self.number_of_residual_blocks):
            encoded_features = self._apply_residual_block(encoded_features)
        network_output = self._decode(encoded_features)
        return keras.Model(network_input, network_output)

    def _encode(self, network_input: keras.KerasTensor) -> LocalAndGlobalFeatures:
        features = self._normalise_and_activate(
            self._convolve(network_input, self.number_of_base_channels, kernel_size=7)
        )
        for step in range(1, self.NUMBER_OF_DOWNSAMPLING_STEPS):
            features = self._normalise_and_activate(
                self._convolve(features, self.number_of_base_channels * 2**step, stride=2)
            )
        return LocalAndGlobalFeatures(
            local_features=self._normalise_and_activate(
                self._convolve(features, self.number_of_local_channels, stride=2)
            ),
            global_features=self._normalise_and_activate(
                self._convolve(features, self.number_of_global_channels, stride=2)
            ),
        )

    def _decode(self, encoded_features: LocalAndGlobalFeatures) -> keras.KerasTensor:
        features = keras.layers.Concatenate()(
            [encoded_features.local_features, encoded_features.global_features]
        )
        for step in reversed(range(self.NUMBER_OF_DOWNSAMPLING_STEPS)):
            features = keras.layers.Conv2DTranspose(
                self.number_of_base_channels * 2**step,
                kernel_size=3,
                strides=2,
                padding="same",
                use_bias=False,
            )(features)
            features = self._normalise_and_activate(features)
        padded_features = ReflectionPadding(padding_size=3)(features)
        return keras.layers.Conv2D(1, kernel_size=7, activation="sigmoid")(padded_features)

    def _apply_residual_block(self, features: LocalAndGlobalFeatures) -> LocalAndGlobalFeatures:
        correction = self._apply_fast_fourier_convolution(features)
        correction = self._apply_fast_fourier_convolution(correction)
        return LocalAndGlobalFeatures(
            local_features=keras.layers.Add()(
                [features.local_features, correction.local_features]
            ),
            global_features=keras.layers.Add()(
                [features.global_features, correction.global_features]
            ),
        )

    def _apply_fast_fourier_convolution(
        self, features: LocalAndGlobalFeatures
    ) -> LocalAndGlobalFeatures:
        local_result = keras.layers.Add()(
            [
                self._convolve(features.local_features, self.number_of_local_channels),
                self._convolve(features.global_features, self.number_of_local_channels),
            ]
        )
        global_result = keras.layers.Add()(
            [
                self._convolve(features.local_features, self.number_of_global_channels),
                self._transform_spectrally(features.global_features),
            ]
        )
        return LocalAndGlobalFeatures(
            local_features=self._normalise_and_activate(local_result),
            global_features=self._normalise_and_activate(global_result),
        )

    def _transform_spectrally(self, global_features: keras.KerasTensor) -> keras.KerasTensor:
        number_of_reduced_channels = self.number_of_global_channels // 2
        reduced_features = self._normalise_and_activate(
            self._mix_channels(global_features, number_of_reduced_channels)
        )
        spectrum = FourierTransform()(reduced_features)
        changed_spectrum = self._normalise_and_activate(
            self._mix_channels(spectrum, 2 * number_of_reduced_channels)
        )
        image_wide_features = InverseFourierTransform()(changed_spectrum, reduced_features)
        combined_features = keras.layers.Add()([reduced_features, image_wide_features])
        return self._mix_channels(combined_features, self.number_of_global_channels)

    @staticmethod
    def _convolve(
        features: keras.KerasTensor,
        number_of_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> keras.KerasTensor:
        padded_features = ReflectionPadding(padding_size=kernel_size // 2)(features)
        return keras.layers.Conv2D(
            number_of_channels, kernel_size, strides=stride, use_bias=False
        )(padded_features)

    @staticmethod
    def _mix_channels(features: keras.KerasTensor, number_of_channels: int) -> keras.KerasTensor:
        return keras.layers.Conv2D(number_of_channels, kernel_size=1, use_bias=False)(features)

    def _normalise_and_activate(self, features: keras.KerasTensor) -> keras.KerasTensor:
        normalised_features = keras.layers.BatchNormalization(
            momentum=self.NORMALISATION_MOMENTUM, epsilon=self.NORMALISATION_EPSILON
        )(features)
        return keras.layers.ReLU()(normalised_features)
