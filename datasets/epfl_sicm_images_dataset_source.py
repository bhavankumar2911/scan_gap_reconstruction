import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy
from numpy.typing import NDArray
from skimage.io import imread

from datasets.dataset_source import DatasetSource


class EpflSicmImagesDatasetSource(DatasetSource):
    dataset_name: str = "epfl_sicm_images"
    IMAGE_FILE_SUFFIXES: frozenset[str] = frozenset({".png", ".tif", ".tiff"})
    EXCLUDED_IMAGE_NAMES: frozenset[str] = frozenset({"2022-04-19_17-02-44__0004r-1newedit.tif"})
    NUMBERED_SERIES_PATTERNS: dict[str, str] = {
        "two_digit_series": r"\d{2}\.gwy\.tiff",
        "three_digit_series": r"\d{3}\.gwy\.tiff",
        "three_digit_second_series": r"\d{3}\.gwy \(2\)\.tiff",
    }
    TIME_LAPSE_2020_PATTERN: str = r"(2020-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})__\d{4}.*\.gwy16bit\.png"
    TIME_LAPSE_2022_PATTERN: str = r"(2022-\d{2}-\d{2})_\d{2}-\d{2}-\d{2}__\d{4}r?\.tiff"
    LONGEST_GAP_WITHIN_SESSION: timedelta = timedelta(minutes=60)

    def group_images_into_sequences(self) -> dict[str, list[str]]:
        sequences: dict[str, list[str]] = {}
        time_lapse_2020_names: list[str] = []
        for image_name in self._list_usable_image_names():
            if re.fullmatch(self.TIME_LAPSE_2020_PATTERN, image_name):
                time_lapse_2020_names.append(image_name)
            else:
                sequence_name = self._name_simple_sequence(image_name)
                sequences.setdefault(sequence_name, []).append(image_name)
        sequences.update(self._group_by_time_gaps(time_lapse_2020_names))
        return sequences

    def find_image_path(self, image_name: str) -> Path:
        return self.dataset_directory / "Images" / image_name

    def load_image(self, image_name: str) -> NDArray[numpy.float32]:
        stored_image = imread(self.find_image_path(image_name))
        if stored_image.dtype not in (numpy.uint8, numpy.uint16):
            raise ValueError(f"The image {image_name} has the type {stored_image.dtype}.")
        if stored_image.ndim == 3:
            stored_image = stored_image[:, :, 0]
        largest_value = numpy.iinfo(stored_image.dtype).max
        return stored_image.astype(numpy.float32) / numpy.float32(largest_value)

    def _list_usable_image_names(self) -> list[str]:
        return sorted(
            path.name
            for path in (self.dataset_directory / "Images").iterdir()
            if path.suffix in self.IMAGE_FILE_SUFFIXES
            and not path.name.startswith(".")
            and path.name not in self.EXCLUDED_IMAGE_NAMES
        )

    def _name_simple_sequence(self, image_name: str) -> str:
        for sequence_name, pattern in self.NUMBERED_SERIES_PATTERNS.items():
            if re.fullmatch(pattern, image_name):
                return sequence_name
        time_lapse_match = re.fullmatch(self.TIME_LAPSE_2022_PATTERN, image_name)
        if time_lapse_match is None:
            raise ValueError(f"The image {image_name} belongs to no known sequence.")
        return f"session_{time_lapse_match.group(1)}"

    def _group_by_time_gaps(self, image_names: list[str]) -> dict[str, list[str]]:
        sessions: dict[str, list[str]] = {}
        session_name = ""
        previous_time = datetime.min
        for image_name in image_names:
            time_text = re.fullmatch(self.TIME_LAPSE_2020_PATTERN, image_name).group(1)
            recording_time = datetime.strptime(time_text, "%Y-%m-%d_%H-%M-%S")
            if recording_time - previous_time > self.LONGEST_GAP_WITHIN_SESSION:
                session_name = f"session_{recording_time:%Y-%m-%d}"
                if session_name in sessions:
                    raise ValueError(f"Two sessions share the name {session_name}.")
                sessions[session_name] = []
            sessions[session_name].append(image_name)
            previous_time = recording_time
        return sessions
