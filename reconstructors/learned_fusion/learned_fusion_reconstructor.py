import keras
import numpy
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from framework.image_reconstructor import ImageReconstructor
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from reconstructors.learned_fusion.fusion_network_builder import FusionNetworkBuilder


class LearnedFusionReconstructor(TrainableImageReconstructor):
    def __init__(
        self,
        interpolation_reconstructor: ImageReconstructor,
        deep_reconstructor: TrainableImageReconstructor,
        number_of_hidden_channels: int,
    ) -> None:
        self.interpolation_reconstructor: ImageReconstructor = interpolation_reconstructor
        self.deep_reconstructor: TrainableImageReconstructor = deep_reconstructor
        self.deep_reconstructor.freeze()
        self.network_builder: FusionNetworkBuilder = FusionNetworkBuilder(number_of_hidden_channels)
        super().__init__()

    def build_model(self) -> keras.Model:
        return self.network_builder.build_network()

    def calculate_upstream_weights_checksum(self) -> str | None:
        return self.deep_reconstructor.calculate_weights_checksum()

    def predict_missing_pixels(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        network_input = self.make_network_input(measured_image, missing_mask)
        return self.model.predict_on_batch(network_input[numpy.newaxis])[0, :, :, 0]

    def make_network_input(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        image_without_missing_pixels = numpy.where(
            missing_mask, numpy.float32(0.0), measured_image
        )
        distance_to_measured_pixels = numpy.log1p(distance_transform_edt(missing_mask))
        return numpy.stack(
            (
                self.interpolation_reconstructor.reconstruct(
                    image_without_missing_pixels, missing_mask
                ),
                self.deep_reconstructor.reconstruct(image_without_missing_pixels, missing_mask),
                missing_mask,
                distance_to_measured_pixels,
            ),
            axis=-1,
        ).astype(numpy.float32)
