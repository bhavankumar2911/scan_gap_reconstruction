from collections.abc import Callable

import keras
import numpy
from numpy.typing import NDArray

from framework.missing_region_mask_maker import MissingRegionMaskMaker
from framework.split_image_provider import NamedImage


class MaskedTrainingImageDataset(keras.utils.PyDataset):
    def __init__(
        self,
        training_images: list[NamedImage],
        mask_maker: MissingRegionMaskMaker,
        make_network_input: Callable[
            [NDArray[numpy.float32], NDArray[numpy.bool_]], NDArray[numpy.float32]
        ],
        batch_size: int,
        crop_size: int,
        crops_per_image: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.training_images: list[NamedImage] = training_images
        self.mask_maker: MissingRegionMaskMaker = mask_maker
        self.make_network_input: Callable[
            [NDArray[numpy.float32], NDArray[numpy.bool_]], NDArray[numpy.float32]
        ] = make_network_input
        self.batch_size: int = batch_size
        self.crop_size: int = crop_size
        self.number_of_samples: int = len(training_images) * crops_per_image
        self.seed: int = seed
        self.epoch: int = 0

    def __len__(self) -> int:
        return self.number_of_samples // self.batch_size

    def __getitem__(self, batch_index: int) -> tuple[NDArray[numpy.float32], NDArray[numpy.float32]]:
        image_order = numpy.random.default_rng((self.seed, self.epoch)).permutation(
            self.number_of_samples
        )
        first_sample = batch_index * self.batch_size
        samples = [
            self._make_sample(sample_index, image_order[sample_index])
            for sample_index in range(first_sample, first_sample + self.batch_size)
        ]
        network_inputs, targets = zip(*samples, strict=True)
        return numpy.stack(network_inputs), numpy.stack(targets)

    def on_epoch_end(self) -> None:
        self.epoch += 1

    def _make_sample(
        self, sample_index: int, ordered_index: int
    ) -> tuple[NDArray[numpy.float32], NDArray[numpy.float32]]:
        random_generator = numpy.random.default_rng((self.seed, self.epoch, sample_index))
        image = self.training_images[ordered_index % len(self.training_images)].pixels
        crop = self._cut_random_crop(image, random_generator)
        pattern_name = random_generator.choice(self.mask_maker.pattern_names)
        missing_mask = self.mask_maker.make_mask(pattern_name, crop.shape, random_generator)
        target = numpy.stack((crop, missing_mask), axis=-1).astype(numpy.float32)
        return self.make_network_input(crop, missing_mask), target

    def _cut_random_crop(
        self, image: NDArray[numpy.float32], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.float32]:
        first_row = random_generator.integers(image.shape[0] - self.crop_size + 1)
        first_column = random_generator.integers(image.shape[1] - self.crop_size + 1)
        crop = image[
            first_row : first_row + self.crop_size, first_column : first_column + self.crop_size
        ]
        if random_generator.random() < 0.5:
            crop = crop[::-1]
        if random_generator.random() < 0.5:
            crop = crop[:, ::-1]
        return crop
