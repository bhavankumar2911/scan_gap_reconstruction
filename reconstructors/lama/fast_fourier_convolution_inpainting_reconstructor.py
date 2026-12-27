import keras
import numpy
from numpy.typing import NDArray

from framework.image_padder import ImagePadder
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from reconstructors.lama.fast_fourier_convolution_network_builder import (
    FastFourierConvolutionNetworkBuilder,
)


class FastFourierConvolutionInpaintingReconstructor(TrainableImageReconstructor):
    def __init__(self, number_of_residual_blocks: int, number_of_base_channels: int) -> None:
        self.network_builder: FastFourierConvolutionNetworkBuilder = (
            FastFourierConvolutionNetworkBuilder(number_of_residual_blocks, number_of_base_channels)
        )
        self.image_padder: ImagePadder = ImagePadder(
            size_multiple=2**FastFourierConvolutionNetworkBuilder.NUMBER_OF_DOWNSAMPLING_STEPS
        )
        super().__init__()

    def build_model(self) -> keras.Model:
        return self.network_builder.build_network()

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
        return self.image_padder.crop_to_shape(network_output[0, :, :, 0], measured_image.shape)

    @staticmethod
    def make_network_input(
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        image_without_missing_pixels = numpy.where(missing_mask, 0.0, measured_image)
        return numpy.stack((image_without_missing_pixels, missing_mask), axis=-1).astype(
            numpy.float32
        )
