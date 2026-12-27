from abc import abstractmethod
from pathlib import Path

import keras

from framework.image_reconstructor import ImageReconstructor


class TrainableImageReconstructor(ImageReconstructor):
    def __init__(self) -> None:
        self.model: keras.Model = self.build_model()

    @abstractmethod
    def build_model(self) -> keras.Model:
        raise NotImplementedError

    @property
    def is_frozen(self) -> bool:
        return not self.model.trainable

    def freeze(self) -> None:
        self.model.trainable = False

    def save_best_model(self, model_path: Path) -> None:
        self.model.save(model_path)

    def load_best_model(self, model_path: Path) -> None:
        self.model = keras.saving.load_model(model_path, compile=False)
