import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy
from numpy.typing import NDArray


class DatasetSource(ABC):
    dataset_name: str
    image_contents_fingerprint: str

    def __init__(self, data_directory: Path) -> None:
        self.dataset_directory: Path = data_directory / "raw" / self.dataset_name

    def calculate_image_contents_fingerprint(self) -> str:
        fingerprint = hashlib.sha256()
        for sequence_name, image_names in sorted(self.group_images_into_sequences().items()):
            for image_name in image_names:
                image_bytes = self.find_image_path(image_name).read_bytes()
                image_checksum = hashlib.sha256(image_bytes).hexdigest()
                fingerprint.update(f"{sequence_name}|{image_name}|{image_checksum}\n".encode())
        return fingerprint.hexdigest()

    @abstractmethod
    def group_images_into_sequences(self) -> dict[str, list[str]]:
        raise NotImplementedError

    @abstractmethod
    def find_image_path(self, image_name: str) -> Path:
        raise NotImplementedError

    @abstractmethod
    def load_image(self, image_name: str) -> NDArray[numpy.float32]:
        raise NotImplementedError
