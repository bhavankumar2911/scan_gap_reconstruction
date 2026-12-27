from dataclasses import dataclass

import numpy
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


@dataclass(frozen=True)
class ReconstructionMetrics:
    mean_squared_error: float
    peak_signal_to_noise_ratio: float
    structural_similarity: float
    pearson_correlation: float
    mean_absolute_error: float
    gradient_pearson_correlation: float
    height_distribution_distance: float
    logarithmic_power_spectrum_error: float


class ReconstructionMetricCalculator:
    SMALLEST_MEAN_SQUARED_ERROR: float = 1e-12
    SMALLEST_SPECTRAL_POWER: float = 1e-12
    STRUCTURAL_SIMILARITY_SMOOTHNESS: float = 1.5

    def calculate_metrics_on_missing_pixels(
        self,
        reconstructed_image: NDArray[numpy.float32],
        true_image: NDArray[numpy.float32],
        missing_mask: NDArray[numpy.bool_],
    ) -> ReconstructionMetrics:
        reconstructed = reconstructed_image.astype(numpy.float64)
        true = true_image.astype(numpy.float64)
        reconstructed_heights = reconstructed[missing_mask]
        true_heights = true[missing_mask]
        errors = reconstructed_heights - true_heights
        mean_squared_error = float(numpy.mean(errors**2))
        return ReconstructionMetrics(
            mean_squared_error=mean_squared_error,
            peak_signal_to_noise_ratio=self._calculate_peak_signal_to_noise_ratio(
                mean_squared_error
            ),
            structural_similarity=self._calculate_structural_similarity(
                reconstructed, true, missing_mask
            ),
            pearson_correlation=self._calculate_pearson_correlation(
                reconstructed_heights, true_heights
            ),
            mean_absolute_error=float(numpy.mean(numpy.abs(errors))),
            gradient_pearson_correlation=self._calculate_pearson_correlation(
                self._collect_gradients(reconstructed, missing_mask),
                self._collect_gradients(true, missing_mask),
            ),
            height_distribution_distance=float(
                numpy.mean(numpy.abs(numpy.sort(reconstructed_heights) - numpy.sort(true_heights)))
            ),
            logarithmic_power_spectrum_error=self._calculate_power_spectrum_error(
                reconstructed, true
            ),
        )

    def _calculate_peak_signal_to_noise_ratio(self, mean_squared_error: float) -> float:
        return float(-10.0 * numpy.log10(max(mean_squared_error, self.SMALLEST_MEAN_SQUARED_ERROR)))

    def _calculate_structural_similarity(
        self,
        reconstructed: NDArray[numpy.float64],
        true: NDArray[numpy.float64],
        missing_mask: NDArray[numpy.bool_],
    ) -> float:
        _, similarity_map = structural_similarity(
            reconstructed,
            true,
            data_range=1.0,
            gaussian_weights=True,
            sigma=self.STRUCTURAL_SIMILARITY_SMOOTHNESS,
            use_sample_covariance=False,
            full=True,
        )
        return float(numpy.mean(similarity_map[missing_mask]))

    @staticmethod
    def _calculate_pearson_correlation(
        first_values: NDArray[numpy.float64], second_values: NDArray[numpy.float64]
    ) -> float:
        first_deviations = first_values - first_values.mean()
        second_deviations = second_values - second_values.mean()
        normalisation = numpy.sqrt(numpy.sum(first_deviations**2) * numpy.sum(second_deviations**2))
        if normalisation == 0.0:
            return float("nan")
        return float(numpy.sum(first_deviations * second_deviations) / normalisation)

    @staticmethod
    def _collect_gradients(
        image: NDArray[numpy.float64], missing_mask: NDArray[numpy.bool_]
    ) -> NDArray[numpy.float64]:
        row_gradient, column_gradient = numpy.gradient(image)
        return numpy.concatenate((row_gradient[missing_mask], column_gradient[missing_mask]))

    def _calculate_power_spectrum_error(
        self, reconstructed: NDArray[numpy.float64], true: NDArray[numpy.float64]
    ) -> float:
        return float(
            numpy.mean(
                numpy.abs(
                    self._calculate_logarithmic_radial_spectrum(reconstructed)
                    - self._calculate_logarithmic_radial_spectrum(true)
                )
            )
        )

    def _calculate_logarithmic_radial_spectrum(
        self, image: NDArray[numpy.float64]
    ) -> NDArray[numpy.float64]:
        number_of_rows, number_of_columns = image.shape
        edge_fading = numpy.outer(numpy.hanning(number_of_rows), numpy.hanning(number_of_columns))
        power = numpy.abs(numpy.fft.fft2((image - image.mean()) * edge_fading)) ** 2 / image.size
        frequencies = numpy.hypot(
            numpy.fft.fftfreq(number_of_rows)[:, numpy.newaxis],
            numpy.fft.fftfreq(number_of_columns)[numpy.newaxis, :],
        )
        number_of_rings = min(image.shape) // 2
        ring_indices = numpy.floor(frequencies * 2 * number_of_rings).astype(numpy.int64)
        is_inside_rings = ring_indices < number_of_rings
        power_sums = numpy.bincount(
            ring_indices[is_inside_rings], power[is_inside_rings], minlength=number_of_rings
        )
        pixel_counts = numpy.bincount(ring_indices[is_inside_rings], minlength=number_of_rings)
        return numpy.log10(power_sums / pixel_counts + self.SMALLEST_SPECTRAL_POWER)
