from functools import cached_property
from pathlib import Path

import numpy
from numpy.typing import NDArray
from skimage.io import imread

from datasets.dataset_source import DatasetSource


class EpflSicmImagesDatasetSource(DatasetSource):
    dataset_name: str = "epfl_sicm_images"
    image_contents_fingerprint: str = (
        "3d6ef30fe9d1f526b5a9e1b5410d34e814ed889c4329fe08d52a588d7a92706e"
    )
    IMAGE_FILE_SUFFIXES: frozenset[str] = frozenset({".png", ".tif", ".tiff"})

    def group_images_into_sequences(self) -> dict[str, list[str]]:
        sequences: dict[str, list[str]] = {}
        for image_name, image_path in sorted(self._image_paths.items()):
            sequences.setdefault(self._name_sequence(image_path), []).append(image_name)
        return sequences

    def find_image_path(self, image_name: str) -> Path:
        return self._image_paths[image_name]

    def load_image(self, image_name: str) -> NDArray[numpy.float32]:
        stored_image = imread(self.find_image_path(image_name))
        if stored_image.dtype not in (numpy.uint8, numpy.uint16):
            raise ValueError(f"The image {image_name} has the type {stored_image.dtype}.")
        if stored_image.ndim == 3:
            stored_image = stored_image[:, :, 0]
        largest_value = numpy.iinfo(stored_image.dtype).max
        return stored_image.astype(numpy.float32) / numpy.float32(largest_value)

    @cached_property
    def _image_paths(self) -> dict[str, Path]:
        images_directory = self.dataset_directory / "Images"
        image_paths: dict[str, Path] = {}
        for image_path in images_directory.rglob("*"):
            if image_path.suffix not in self.IMAGE_FILE_SUFFIXES or image_path.name[0] == ".":
                continue
            if len(image_path.relative_to(images_directory).parts) != 3:
                raise ValueError(
                    f"The image {image_path} is not stored as Images/<group>/<session>/<frame>."
                )
            if image_path.name in image_paths:
                raise ValueError(f"The image name {image_path.name} exists more than once.")
            image_paths[image_path.name] = image_path
        if not image_paths:
            raise FileNotFoundError(f"No images were found in {images_directory}.")
        return image_paths

    @staticmethod
    def _name_sequence(image_path: Path) -> str:
        session_directory = image_path.parent
        return f"{session_directory.parent.name}__{session_directory.name}"
