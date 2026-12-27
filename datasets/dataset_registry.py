from pathlib import Path

from datasets.dataset_source import DatasetSource
from datasets.epfl_sicm_images_dataset_source import EpflSicmImagesDatasetSource


class DatasetRegistry:
    DATASET_SOURCE_CLASSES: dict[str, type[DatasetSource]] = {
        EpflSicmImagesDatasetSource.dataset_name: EpflSicmImagesDatasetSource,
    }

    def make_dataset_source(self, dataset_name: str, data_directory: Path) -> DatasetSource:
        return self.DATASET_SOURCE_CLASSES[dataset_name](data_directory)
