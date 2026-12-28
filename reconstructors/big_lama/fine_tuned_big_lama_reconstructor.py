from pathlib import Path

import keras
import numpy
from numpy.typing import NDArray

from framework.image_padder import ImagePadder
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from pretrained_models.pretrained_big_lama_layer_maker import (
    PretrainedBigLamaLayer,
    PretrainedBigLamaLayerMaker,
)


class FineTunedBigLamaReconstructor(TrainableImageReconstructor):
    BEST_MODEL_FILE_SUFFIX: str = ".pt"
    HAS_PRETRAINED_STARTING_WEIGHTS: bool = True
    IMAGE_SIZE_MULTIPLE: int = 8

    def __init__(self, weight_path: Path) -> None:
        self.weight_path: Path = weight_path
        self.layer_maker: PretrainedBigLamaLayerMaker = PretrainedBigLamaLayerMaker()
        self.image_padder: ImagePadder = ImagePadder(self.IMAGE_SIZE_MULTIPLE)
        super().__init__()

    def build_model(self) -> keras.Model:
        self.big_lama_layer: PretrainedBigLamaLayer = self.layer_maker.make_layer(self.weight_path)
        network_input = keras.Input((None, None, 2))
        return keras.Model(network_input, self.big_lama_layer(network_input))

    def save_best_model(self, model_path: Path) -> None:
        self.layer_maker.save_layer(self.big_lama_layer, model_path)

    def load_best_model(self, model_path: Path) -> None:
        self.weight_path = model_path
        self.model = self.build_model()

    def predict_missing_pixels(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        network_input = self.make_network_input(
            self.image_padder.pad_to_size_multiple(measured_image),
            self.image_padder.pad_to_size_multiple(missing_mask),
        )
        network_output = self.model.predict_on_batch(network_input[numpy.newaxis])
        predicted_image = self.image_padder.crop_to_shape(
            network_output[0, :, :, 0], measured_image.shape
        )
        return numpy.clip(predicted_image, 0.0, 1.0)

    def make_network_input(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        image_without_missing_pixels = numpy.where(missing_mask, 0.0, measured_image)
        return numpy.stack((image_without_missing_pixels, missing_mask), axis=-1).astype(
            numpy.float32
        )
