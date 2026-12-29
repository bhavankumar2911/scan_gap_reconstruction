import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from datasets.dataset_source import DatasetSource


@dataclass(frozen=True)
class SequenceLevelSplit:
    fingerprint: str
    parts: dict[str, dict[str, list[str]]]


class SequenceLevelSplitLoader:
    PART_NAMES: tuple[str, ...] = ("train", "validation", "calibration", "test")

    def __init__(self, split_path: Path) -> None:
        self.split_path: Path = split_path

    def load_split(self) -> SequenceLevelSplit:
        stored_split = json.loads(self.split_path.read_text(encoding="utf-8"))
        files_per_part: dict[str, list[str]] = stored_split["files"]
        fingerprint = self._calculate_fingerprint(files_per_part)
        if fingerprint != stored_split["fingerprint_sha256"]:
            raise ValueError(f"The file lists in {self.split_path} were changed.")
        parts = {
            part_name: self._group_files_into_sequences(files_per_part[part_name])
            for part_name in self.PART_NAMES
        }
        self._check_that_parts_share_no_sequence(parts)
        return SequenceLevelSplit(fingerprint, parts)

    def load_verified_split(self, dataset_source: DatasetSource) -> SequenceLevelSplit:
        split = self.load_split()
        split_sequences = {
            sequence_name: sorted(image_names)
            for sequences in split.parts.values()
            for sequence_name, image_names in sequences.items()
        }
        stored_sequences = dataset_source.group_images_into_sequences()
        if split_sequences != stored_sequences:
            differing_names = sorted(
                name
                for name in split_sequences.keys() | stored_sequences.keys()
                if split_sequences.get(name) != stored_sequences.get(name)
            )
            raise ValueError(
                f"The images of these sequences do not match the frozen split: {differing_names}."
            )
        if (
            dataset_source.calculate_image_contents_fingerprint()
            != dataset_source.image_contents_fingerprint
        ):
            raise ValueError("The contents of the image files were changed.")
        return split

    @staticmethod
    def _calculate_fingerprint(files_per_part: dict[str, list[str]]) -> str:
        serialised_files = json.dumps(files_per_part, sort_keys=True)
        return hashlib.sha256(serialised_files.encode("utf-8")).hexdigest()

    @staticmethod
    def _group_files_into_sequences(file_paths: list[str]) -> dict[str, list[str]]:
        sequences: dict[str, list[str]] = {}
        for file_path in file_paths:
            group_name, session_name, image_name = file_path.split("/")
            sequences.setdefault(f"{group_name}__{session_name}", []).append(image_name)
        return sequences

    @staticmethod
    def _check_that_parts_share_no_sequence(parts: dict[str, dict[str, list[str]]]) -> None:
        sequence_names = [name for sequences in parts.values() for name in sequences]
        if len(sequence_names) != len(set(sequence_names)):
            raise ValueError("A sequence belongs to more than one part of the split.")
