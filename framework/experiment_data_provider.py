from pathlib import Path

from datasets.dataset_registry import DatasetRegistry
from datasets.dataset_source import DatasetSource
from framework.experiment_configuration_loader import ExperimentConfiguration
from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.missing_region_mask_maker import MissingRegionMaskMaker
from framework.sequence_level_split_loader import (
    SequenceLevelSplit,
    SequenceLevelSplitLoader,
)
from framework.split_image_provider import NamedImage, SplitImageProvider


def select_evenly_spaced(images: list[NamedImage], number_of_images: int) -> list[NamedImage]:
    number_of_selected_images = min(number_of_images, len(images))
    return [
        images[index * len(images) // number_of_selected_images]
        for index in range(number_of_selected_images)
    ]


class ExperimentDataProvider:
    DATASET_NAME: str = "epfl_sicm_images"
    QUICK_RUN_TRAINING_IMAGES: int = 8
    QUICK_RUN_VALIDATION_IMAGES: int = 3

    def __init__(
        self, data_directory: Path, split_path: Path, configuration: ExperimentConfiguration
    ) -> None:
        dataset_source: DatasetSource = DatasetRegistry().make_dataset_source(
            self.DATASET_NAME, data_directory
        )
        self.split: SequenceLevelSplit = SequenceLevelSplitLoader(
            split_path
        ).load_verified_split(dataset_source)
        self.image_provider: SplitImageProvider = SplitImageProvider(dataset_source, self.split)
        self.mask_maker: MissingRegionMaskMaker = MissingRegionMaskMaker(
            configuration.training.seed
        )
        self.is_quick_run: bool = configuration.training.quick_run
        self.validation_images: list[NamedImage] = self.image_provider.load_images("validation")

    def load_training_images(self) -> list[NamedImage]:
        training_images = self.image_provider.load_images("train")
        if self.is_quick_run:
            return select_evenly_spaced(training_images, self.QUICK_RUN_TRAINING_IMAGES)
        return training_images

    def make_training_monitoring_evaluator(self, number_of_images: int) -> MaskedImageEvaluator:
        return self._make_evaluator(
            select_evenly_spaced(self.image_provider.load_images("train"), number_of_images),
            "training_monitoring",
        )

    def make_selection_evaluator(self, number_of_selection_images: int) -> MaskedImageEvaluator:
        return self._make_evaluator(
            select_evenly_spaced(self.validation_images, number_of_selection_images),
            "checkpoint_selection",
        )

    def make_validation_evaluator(self) -> MaskedImageEvaluator:
        validation_images = self.validation_images
        if self.is_quick_run:
            validation_images = select_evenly_spaced(
                validation_images, self.QUICK_RUN_VALIDATION_IMAGES
            )
        return self._make_evaluator(validation_images, "development_evaluation")

    def _make_evaluator(self, images: list[NamedImage], mask_purpose: str) -> MaskedImageEvaluator:
        return MaskedImageEvaluator(images, self.mask_maker, mask_purpose, self.DATASET_NAME)
