from dataclasses import dataclass

import numpy
from numpy.typing import NDArray

from datasets.dataset_source import DatasetSource
from framework.sequence_level_dataset_splitter import SequenceLevelSplit


@dataclass(frozen=True)
class NamedImage:
    name: str
    sequence_name: str
    pixels: NDArray[numpy.float32]


class SplitImageProvider:
    AVAILABLE_PART_NAMES: frozenset[str] = frozenset({"train", "validation", "calibration"})

    def __init__(self, dataset_source: DatasetSource, split: SequenceLevelSplit) -> None:
        self.dataset_source: DatasetSource = dataset_source
        self.split: SequenceLevelSplit = split

    def load_images(self, part_name: str) -> list[NamedImage]:
        if part_name not in self.AVAILABLE_PART_NAMES:
            raise PermissionError(f"The images of the part {part_name} are locked.")
        return [
            NamedImage(image_name, sequence_name, self.dataset_source.load_image(image_name))
            for sequence_name, image_names in self.split.parts[part_name].items()
            for image_name in image_names
        ]
