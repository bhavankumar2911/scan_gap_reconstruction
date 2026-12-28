from dataclasses import dataclass

import numpy
from numpy.typing import NDArray

from framework.image_reconstructor import ImageReconstructor
from framework.missing_region_mask_maker import MissingRegionMaskMaker
from framework.reconstruction_metric_calculator import (
    ReconstructionMetricCalculator,
    ReconstructionMetrics,
)
from framework.split_image_provider import NamedImage


@dataclass(frozen=True)
class ImageEvaluation:
    image_name: str
    sequence_name: str
    pattern_name: str
    metrics: ReconstructionMetrics


class MaskedImageEvaluator:
    def __init__(
        self,
        images: list[NamedImage],
        mask_maker: MissingRegionMaskMaker,
        mask_purpose: str,
        dataset_name: str,
    ) -> None:
        self.images: list[NamedImage] = images
        self.mask_maker: MissingRegionMaskMaker = mask_maker
        self.mask_purpose: str = mask_purpose
        self.dataset_name: str = dataset_name
        self.metric_calculator: ReconstructionMetricCalculator = ReconstructionMetricCalculator()

    def evaluate(self, reconstructor: ImageReconstructor) -> list[ImageEvaluation]:
        return [
            self._evaluate_image(reconstructor, image, pattern_name)
            for image in self.images
            for pattern_name in self.mask_maker.pattern_names
        ]

    def hide_missing_pixels(
        self, image: NamedImage, pattern_name: str
    ) -> tuple[NDArray[numpy.float32], NDArray[numpy.bool_]]:
        missing_mask = self.mask_maker.make_fixed_mask(
            self.mask_purpose, self.dataset_name, image.name, pattern_name, image.pixels.shape
        )
        return numpy.where(missing_mask, numpy.float32(0.0), image.pixels), missing_mask

    def _evaluate_image(
        self, reconstructor: ImageReconstructor, image: NamedImage, pattern_name: str
    ) -> ImageEvaluation:
        measured_image, missing_mask = self.hide_missing_pixels(image, pattern_name)
        reconstructed_image = reconstructor.reconstruct(measured_image, missing_mask)
        self._check_guarantees(reconstructed_image, image.pixels, missing_mask)
        metrics = self.metric_calculator.calculate_metrics_on_missing_pixels(
            reconstructed_image, image.pixels, missing_mask
        )
        return ImageEvaluation(image.name, image.sequence_name, pattern_name, metrics)

    @staticmethod
    def _check_guarantees(
        reconstructed_image: NDArray[numpy.float32],
        true_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> None:
        if (
            reconstructed_image.shape != true_image.shape
            or reconstructed_image.dtype != numpy.float32
        ):
            raise ValueError("The reconstruction has the wrong shape or type.")
        if not numpy.isfinite(reconstructed_image).all():
            raise ValueError("The reconstruction contains values that are not finite.")
        if reconstructed_image.min() < 0.0 or reconstructed_image.max() > 1.0:
            raise ValueError("The reconstruction leaves the range from 0 to 1.")
        if not numpy.array_equal(reconstructed_image[~missing_mask], true_image[~missing_mask]):
            raise ValueError("The reconstruction changed measured pixels.")
