import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


@dataclass(frozen=True)
class PretrainedWeightFile:
    file_name: str
    download_address: str
    checksum: str


class PretrainedWeightDownloader:
    CONNECTION_TIMEOUT_IN_SECONDS: int = 60
    WEIGHT_FILES: dict[str, PretrainedWeightFile] = {
        "official_big_lama": PretrainedWeightFile(
            file_name="big-lama.pt",
            download_address=(
                "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
            ),
            checksum="e3aa4aaa15225a33ec84f9f4bc47e500",
        ),
    }

    def __init__(self, pretrained_weights_directory: Path) -> None:
        self.pretrained_weights_directory: Path = pretrained_weights_directory

    def provide_weight_file(self, weights_name: str) -> Path:
        if weights_name not in self.WEIGHT_FILES:
            raise ValueError(f"Unknown pretrained weights {weights_name}.")
        weight_file = self.WEIGHT_FILES[weights_name]
        weight_path = self.pretrained_weights_directory / weight_file.file_name
        if not weight_path.exists():
            self._download(weight_file, weight_path)
        self._check_checksum(weight_path, weight_file)
        return weight_path

    def _download(self, weight_file: PretrainedWeightFile, weight_path: Path) -> None:
        self.pretrained_weights_directory.mkdir(parents=True, exist_ok=True)
        partial_path = weight_path.with_name(weight_path.name + ".part")
        try:
            with (
                urlopen(
                    weight_file.download_address, timeout=self.CONNECTION_TIMEOUT_IN_SECONDS
                ) as response,
                partial_path.open("wb") as partial_file,
            ):
                shutil.copyfileobj(response, partial_file)
            self._check_checksum(partial_path, weight_file)
            partial_path.rename(weight_path)
        finally:
            partial_path.unlink(missing_ok=True)

    @staticmethod
    def _check_checksum(weight_path: Path, weight_file: PretrainedWeightFile) -> None:
        with weight_path.open("rb") as file:
            checksum = hashlib.file_digest(file, "md5").hexdigest()
        if checksum != weight_file.checksum:
            raise ValueError(f"The file {weight_path} has the wrong checksum {checksum}.")
