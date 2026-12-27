from abc import ABC, abstractmethod
from pathlib import Path

import numpy
from numpy.typing import NDArray


class DatasetSource(ABC):
    dataset_name: str

    def __init__(self, data_directory: Path) -> None:
        self.dataset_directory: Path = data_directory / "raw" / self.dataset_name

    @abstractmethod
    def group_images_into_sequences(self) -> dict[str, list[str]]:
        raise NotImplementedError

    @abstractmethod
    def find_image_path(self, image_name: str) -> Path:
        raise NotImplementedError

    @abstractmethod
    def load_image(self, image_name: str) -> NDArray[numpy.float32]:
        raise NotImplementedError
