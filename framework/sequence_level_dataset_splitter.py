import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from datasets.dataset_source import DatasetSource


@dataclass(frozen=True)
class SequenceLevelSplit:
    dataset_name: str
    fingerprint: str
    parts: dict[str, dict[str, list[str]]]


class SequenceLevelDatasetSplitter:
    SEQUENCE_NAMES_PER_PART: dict[str, tuple[str, ...]] = {
        "train": (
            "three_digit_series",
            "session_2020-06-09",
            "session_2022-01-25",
            "session_2022-02-18",
            "session_2022-03-11",
            "session_2022-04-12",
            "session_2022-04-13",
            "session_2022-04-19",
            "session_2022-04-25",
            "session_2022-04-26",
        ),
        "validation": ("two_digit_series", "session_2020-06-05", "session_2022-04-20"),
        "calibration": ("session_2020-06-04", "session_2022-04-14"),
        "test": ("three_digit_second_series", "session_2020-06-16", "session_2022-04-22"),
    }

    def __init__(self, dataset_source: DatasetSource, split_path: Path) -> None:
        self.dataset_source: DatasetSource = dataset_source
        self.split_path: Path = split_path

    def create_split(self) -> SequenceLevelSplit:
        if self.split_path.exists():
            raise FileExistsError(f"The split {self.split_path} is frozen and already exists.")
        split = self._split_into_four_parts()
        self.split_path.parent.mkdir(parents=True, exist_ok=True)
        self.split_path.write_text(json.dumps(asdict(split), indent=2) + "\n", encoding="utf-8")
        return split

    def load_verified_split(self) -> SequenceLevelSplit:
        frozen_split = SequenceLevelSplit(**json.loads(self.split_path.read_text(encoding="utf-8")))
        if self._split_into_four_parts() != frozen_split:
            raise ValueError("The images do not match the frozen split.")
        return frozen_split

    def _split_into_four_parts(self) -> SequenceLevelSplit:
        sequences = self.dataset_source.group_images_into_sequences()
        assigned_names = [
            name for names in self.SEQUENCE_NAMES_PER_PART.values() for name in names
        ]
        if sorted(assigned_names) != sorted(sequences):
            raise ValueError("The sequences found do not match the sequences in the split.")
        parts = {
            part_name: {name: sequences[name] for name in sequence_names}
            for part_name, sequence_names in self.SEQUENCE_NAMES_PER_PART.items()
        }
        return SequenceLevelSplit(
            dataset_name=self.dataset_source.dataset_name,
            fingerprint=self._calculate_fingerprint(parts),
            parts=parts,
        )

    def _calculate_fingerprint(self, parts: dict[str, dict[str, list[str]]]) -> str:
        fingerprint = hashlib.sha256()
        for part_name, sequences in parts.items():
            for sequence_name, image_names in sequences.items():
                for image_name in image_names:
                    image_bytes = self.dataset_source.find_image_path(image_name).read_bytes()
                    image_checksum = hashlib.sha256(image_bytes).hexdigest()
                    entry = f"{part_name}|{sequence_name}|{image_name}|{image_checksum}\n"
                    fingerprint.update(entry.encode("utf-8"))
        return fingerprint.hexdigest()
