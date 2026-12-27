import zlib
from collections.abc import Callable

import numpy
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter


class MissingRegionMaskMaker:
    RANDOM_ROWS_MISSING_SHARE: float = 0.30
    REGULAR_ROWS_KEPT_INTERVAL: int = 4
    DROPOUT_AFFECTED_ROWS_SHARE: float = 0.50
    DROPOUT_MISSING_SHARE: float = 0.09
    DROPOUT_SHORTEST_RUN: int = 3
    DROPOUT_LONGEST_RUN: int = 12
    SCAR_MISSING_SHARE: float = 0.17
    SCAR_NUMBER_OF_BANDS: int = 3
    SCAR_BAND_THICKNESS_SHARE: float = 0.03
    MIXED_MISSING_SHARE: float = 0.22
    MIXED_LINES_SHARE: float = 0.05
    MIXED_LINES_AND_LAKES_SHARE: float = 0.15
    MIXED_LAKE_SMOOTHNESS: float = 12.0
    MIXED_BLOB_SMOOTHNESS: float = 4.0

    def __init__(self, global_seed: int) -> None:
        self.global_seed: int = global_seed
        self._pattern_makers: dict[
            str,
            Callable[[tuple[int, int], numpy.random.Generator], NDArray[numpy.bool_]],
        ] = {
            "random_rows": self._make_random_rows,
            "regular_rows": self._make_regular_rows,
            "pixel_dropouts": self._make_pixel_dropouts,
            "scan_scars": self._make_scan_scars,
            "mixed_regions": self._make_mixed_regions,
        }

    @property
    def pattern_names(self) -> tuple[str, ...]:
        return tuple(self._pattern_makers)

    def make_mask(
        self, pattern_name: str, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        return self._pattern_makers[pattern_name](shape, random_generator)

    def make_fixed_mask(
        self,
        purpose: str,
        dataset_name: str,
        image_name: str,
        pattern_name: str,
        shape: tuple[int, int],
    ) -> NDArray[numpy.bool_]:
        seed_text = f"{self.global_seed}|{purpose}|{dataset_name}|{image_name}|{pattern_name}"
        random_generator = numpy.random.default_rng(zlib.crc32(seed_text.encode("utf-8")))
        return self.make_mask(pattern_name, shape, random_generator)

    def _make_random_rows(
        self, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        mask = numpy.zeros(shape, dtype=numpy.bool_)
        number_of_missing_rows = round(self.RANDOM_ROWS_MISSING_SHARE * shape[0])
        mask[random_generator.choice(shape[0], number_of_missing_rows, replace=False)] = True
        return mask

    def _make_regular_rows(
        self, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        mask = numpy.ones(shape, dtype=numpy.bool_)
        mask[:: self.REGULAR_ROWS_KEPT_INTERVAL] = False
        return mask

    def _make_pixel_dropouts(
        self, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        number_of_rows, number_of_columns = shape
        mask = numpy.zeros(shape, dtype=numpy.bool_)
        number_of_affected_rows = round(self.DROPOUT_AFFECTED_ROWS_SHARE * number_of_rows)
        missing_pixels_per_row = round(
            self.DROPOUT_MISSING_SHARE / self.DROPOUT_AFFECTED_ROWS_SHARE * number_of_columns
        )
        for row in random_generator.choice(number_of_rows, number_of_affected_rows, replace=False):
            while mask[row].sum() < missing_pixels_per_row:
                run_length = random_generator.integers(
                    self.DROPOUT_SHORTEST_RUN, self.DROPOUT_LONGEST_RUN, endpoint=True
                )
                first_column = random_generator.integers(number_of_columns)
                mask[row, first_column : first_column + run_length] = True
        return mask

    def _make_scan_scars(
        self, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        number_of_rows = shape[0]
        is_row_missing = numpy.zeros(number_of_rows, dtype=numpy.bool_)
        band_thickness = max(2, round(self.SCAR_BAND_THICKNESS_SHARE * number_of_rows))
        for _ in range(self.SCAR_NUMBER_OF_BANDS):
            first_row = random_generator.integers(number_of_rows - band_thickness + 1)
            is_row_missing[first_row : first_row + band_thickness] = True
        number_of_single_rows = max(
            0, round(self.SCAR_MISSING_SHARE * number_of_rows) - int(is_row_missing.sum())
        )
        measured_rows = numpy.flatnonzero(~is_row_missing)
        is_row_missing[
            random_generator.choice(measured_rows, number_of_single_rows, replace=False)
        ] = True
        return numpy.repeat(is_row_missing[:, numpy.newaxis], shape[1], axis=1)

    def _make_mixed_regions(
        self, shape: tuple[int, int], random_generator: numpy.random.Generator
    ) -> NDArray[numpy.bool_]:
        mask = numpy.zeros(shape, dtype=numpy.bool_)
        number_of_lines = round(self.MIXED_LINES_SHARE * shape[0])
        mask[random_generator.choice(shape[0], number_of_lines, replace=False)] = True
        self._add_smooth_regions(
            mask, self.MIXED_LAKE_SMOOTHNESS, self.MIXED_LINES_AND_LAKES_SHARE, random_generator
        )
        self._add_smooth_regions(
            mask, self.MIXED_BLOB_SMOOTHNESS, self.MIXED_MISSING_SHARE, random_generator
        )
        return mask

    @staticmethod
    def _add_smooth_regions(
        mask: NDArray[numpy.bool_],
        smoothness: float,
        total_missing_share: float,
        random_generator: numpy.random.Generator,
    ) -> None:
        smooth_noise = gaussian_filter(random_generator.standard_normal(mask.shape), smoothness)
        smooth_noise[mask] = -numpy.inf
        number_of_new_pixels = round(total_missing_share * mask.size) - int(mask.sum())
        highest_positions = numpy.argsort(smooth_noise, axis=None)[-number_of_new_pixels:]
        mask.flat[highest_positions] = True
