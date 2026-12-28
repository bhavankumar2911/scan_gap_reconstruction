import hashlib
from abc import abstractmethod
from pathlib import Path

import keras
import numpy
from numpy.typing import NDArray

from framework.image_reconstructor import ImageReconstructor


class TrainableImageReconstructor(ImageReconstructor):
    BEST_MODEL_FILE_SUFFIX: str = ".keras"
    HAS_PRETRAINED_STARTING_WEIGHTS: bool = False

    def __init__(self) -> None:
        self.model: keras.Model = self.build_model()

    @abstractmethod
    def build_model(self) -> keras.Model:
        raise NotImplementedError

    @abstractmethod
    def make_network_input(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        raise NotImplementedError

    @property
    def is_frozen(self) -> bool:
        return not self.model.trainable

    def freeze(self) -> None:
        self.model.trainable = False

    def calculate_weights_checksum(self) -> str:
        checksum = hashlib.sha256()
        for weights in self.model.get_weights():
            checksum.update(numpy.ascontiguousarray(weights).tobytes())
        return checksum.hexdigest()

    def calculate_upstream_weights_checksum(self) -> str | None:
        return None

    def save_best_model(self, model_path: Path) -> None:
        self.model.save(model_path)

    def load_best_model(self, model_path: Path) -> None:
        self.model = keras.saving.load_model(model_path, compile=False)
