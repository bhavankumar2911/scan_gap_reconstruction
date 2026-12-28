import keras
from keras import ops


@keras.saving.register_keras_serializable(package="scan_gap_reconstruction")
class WeightedImageBlending(keras.layers.Layer):
    def call(
        self, network_input: keras.KerasTensor, deep_image_weight: keras.KerasTensor
    ) -> keras.KerasTensor:
        interpolated_image = network_input[..., 0:1]
        deep_image = network_input[..., 1:2]
        blended_image = (
            deep_image_weight * deep_image + (1.0 - deep_image_weight) * interpolated_image
        )
        return ops.clip(blended_image, 0.0, 1.0)

    def compute_output_shape(
        self,
        network_input_shape: tuple[int | None, ...],
        deep_image_weight_shape: tuple[int | None, ...],
    ) -> tuple[int | None, ...]:
        return deep_image_weight_shape


class FusionNetworkBuilder:
    NUMBER_OF_INPUT_CHANNELS: int = 4
    NUMBER_OF_HIDDEN_LAYERS: int = 3

    def __init__(self, number_of_hidden_channels: int) -> None:
        self.number_of_hidden_channels: int = number_of_hidden_channels

    def build_network(self) -> keras.Model:
        network_input = keras.Input((None, None, self.NUMBER_OF_INPUT_CHANNELS))
        features = network_input
        for _ in range(self.NUMBER_OF_HIDDEN_LAYERS):
            features = keras.layers.Conv2D(
                self.number_of_hidden_channels, kernel_size=3, padding="same", activation="relu"
            )(features)
        deep_image_weight = keras.layers.Conv2D(1, kernel_size=1, activation="sigmoid")(features)
        return keras.Model(
            network_input, WeightedImageBlending()(network_input, deep_image_weight)
        )
