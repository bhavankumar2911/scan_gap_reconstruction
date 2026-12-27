from abc import ABC, abstractmethod

import numpy
from numpy.typing import NDArray


class ImageReconstructor(ABC):
    def reconstruct(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        self._check_inputs(measured_image, missing_mask)
        predicted_image = self.predict_missing_pixels(measured_image, missing_mask)
        if predicted_image.shape != measured_image.shape:
            raise ValueError("The predicted image must have the same shape as the measured image.")
        return self._restore_measured_pixels(predicted_image, measured_image, missing_mask)

    @abstractmethod
    def predict_missing_pixels(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        raise NotImplementedError

    @staticmethod
    def _check_inputs(
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> None:
        if measured_image.ndim != 2:
            raise ValueError("The measured image must have exactly two dimensions.")
        if measured_image.dtype != numpy.float32:
            raise TypeError("The measured image must have the type float32.")
        if missing_mask.dtype != numpy.bool_:
            raise TypeError("The missing mask must have the type bool.")
        if missing_mask.shape != measured_image.shape:
            raise ValueError("The missing mask must have the same shape as the measured image.")

    @staticmethod
    def _restore_measured_pixels(
        predicted_image: NDArray[numpy.float32],
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        return numpy.where(missing_mask, predicted_image, measured_image).astype(numpy.float32)
