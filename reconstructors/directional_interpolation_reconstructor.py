from dataclasses import dataclass

import numpy
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from framework.image_reconstructor import ImageReconstructor


@dataclass(frozen=True)
class InterpolationDirection:
    row_step: int
    column_step: int

    @property
    def step_length(self) -> float:
        return float(numpy.hypot(self.row_step, self.column_step))

    @property
    def opposite(self) -> "InterpolationDirection":
        return InterpolationDirection(-self.row_step, -self.column_step)


@dataclass(frozen=True)
class NearestMeasuredNeighbours:
    values: NDArray[numpy.float64]
    distances: NDArray[numpy.float64]
    are_found: NDArray[numpy.bool_]


@dataclass(frozen=True)
class DirectionalEstimate:
    values: NDArray[numpy.float64]
    weights: NDArray[numpy.float64]


class NearestMeasuredNeighbourFinder:
    def find_neighbours(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
        direction: InterpolationDirection,
    ) -> NearestMeasuredNeighbours:
        number_of_rows, number_of_columns = measured_image.shape
        rows, columns = numpy.nonzero(missing_mask)
        values = numpy.zeros(rows.size, dtype=numpy.float64)
        distances = numpy.zeros(rows.size, dtype=numpy.float64)
        are_found = numpy.zeros(rows.size, dtype=numpy.bool_)
        searching_indices = numpy.arange(rows.size)
        number_of_steps = 0

        while searching_indices.size > 0:
            number_of_steps += 1
            visited_rows = rows[searching_indices] + number_of_steps * direction.row_step
            visited_columns = columns[searching_indices] + number_of_steps * direction.column_step
            is_inside_image = (
                (visited_rows >= 0)
                & (visited_rows < number_of_rows)
                & (visited_columns >= 0)
                & (visited_columns < number_of_columns)
            )
            searching_indices = searching_indices[is_inside_image]
            visited_rows = visited_rows[is_inside_image]
            visited_columns = visited_columns[is_inside_image]

            is_measured = ~missing_mask[visited_rows, visited_columns]
            finished_indices = searching_indices[is_measured]
            values[finished_indices] = measured_image[
                visited_rows[is_measured], visited_columns[is_measured]
            ]
            distances[finished_indices] = number_of_steps * direction.step_length
            are_found[finished_indices] = True
            searching_indices = searching_indices[~is_measured]

        return NearestMeasuredNeighbours(values, distances, are_found)


class DirectionalInterpolationReconstructor(ImageReconstructor):
    INTERPOLATION_DIRECTIONS: tuple[InterpolationDirection, ...] = (
        InterpolationDirection(row_step=1, column_step=0),
        InterpolationDirection(row_step=0, column_step=1),
        InterpolationDirection(row_step=1, column_step=1),
        InterpolationDirection(row_step=1, column_step=-1),
    )

    def __init__(self, gap_length_exponent: float, height_difference_softening: float) -> None:
        if gap_length_exponent < 0:
            raise ValueError("The gap length exponent must not be negative.")
        if height_difference_softening <= 0:
            raise ValueError("The height difference softening must be positive.")
        self.gap_length_exponent: float = gap_length_exponent
        self.height_difference_softening: float = height_difference_softening
        self.neighbour_finder: NearestMeasuredNeighbourFinder = NearestMeasuredNeighbourFinder()

    def predict_missing_pixels(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        if missing_mask.all():
            raise ValueError("At least one pixel must be measured.")
        estimates = [
            self._estimate_along_direction(measured_image, missing_mask, direction)
            for direction in self.INTERPOLATION_DIRECTIONS
        ]
        predicted_image = self._copy_nearest_measured_pixels(measured_image, missing_mask)
        predicted_image[missing_mask] = self._combine_estimates(
            estimates, fallback_values=predicted_image[missing_mask]
        )
        return predicted_image

    def _estimate_along_direction(
        self,
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
        direction: InterpolationDirection,
    ) -> DirectionalEstimate:
        following = self.neighbour_finder.find_neighbours(measured_image, missing_mask, direction)
        preceding = self.neighbour_finder.find_neighbours(
            measured_image, missing_mask, direction.opposite
        )
        has_both_neighbours = following.are_found & preceding.are_found
        gap_lengths = numpy.where(
            has_both_neighbours, preceding.distances + following.distances, 1.0
        )
        relative_positions = preceding.distances / gap_lengths
        values = (
            1.0 - relative_positions
        ) * preceding.values + relative_positions * following.values
        weights = self._calculate_weights(
            gap_lengths, numpy.abs(following.values - preceding.values)
        )
        return DirectionalEstimate(
            values=numpy.where(has_both_neighbours, values, 0.0),
            weights=numpy.where(has_both_neighbours, weights, 0.0),
        )

    def _calculate_weights(
        self,
        gap_lengths: NDArray[numpy.float64],
        height_differences: NDArray[numpy.float64],
    ) -> NDArray[numpy.float64]:
        return 1.0 / (
            gap_lengths**self.gap_length_exponent
            * (height_differences + self.height_difference_softening)
        )

    @staticmethod
    def _combine_estimates(
        estimates: list[DirectionalEstimate],
        fallback_values: NDArray[numpy.float32],
    ) -> NDArray[numpy.float64]:
        weighted_value_sums = numpy.sum(
            [estimate.weights * estimate.values for estimate in estimates], axis=0
        )
        weight_sums = numpy.sum([estimate.weights for estimate in estimates], axis=0)
        combined_values = fallback_values.astype(numpy.float64)
        numpy.divide(
            weighted_value_sums, weight_sums, out=combined_values, where=weight_sums > 0
        )
        return combined_values

    @staticmethod
    def _copy_nearest_measured_pixels(
        measured_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> NDArray[numpy.float32]:
        nearest_rows, nearest_columns = distance_transform_edt(
            missing_mask, return_distances=False, return_indices=True
        )
        return measured_image[nearest_rows, nearest_columns]
