import numpy
from numpy.typing import NDArray


class ImagePadder:
    def __init__(self, size_multiple: int) -> None:
        self.size_multiple: int = size_multiple

    def pad_to_size_multiple[PixelType: numpy.generic](
        self, image: NDArray[PixelType]
    ) -> NDArray[PixelType]:
        number_of_rows, number_of_columns = image.shape
        missing_rows = -number_of_rows % self.size_multiple
        missing_columns = -number_of_columns % self.size_multiple
        return numpy.pad(image, ((0, missing_rows), (0, missing_columns)), mode="reflect")

    @staticmethod
    def crop_to_shape[PixelType: numpy.generic](
        padded_image: NDArray[PixelType], original_shape: tuple[int, ...]
    ) -> NDArray[PixelType]:
        number_of_rows, number_of_columns = original_shape
        return padded_image[:number_of_rows, :number_of_columns]
