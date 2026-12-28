from pathlib import Path

import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from framework.image_reconstructor import ImageReconstructor
from framework.masked_image_evaluator import ImageEvaluation, MaskedImageEvaluator
from framework.split_image_provider import NamedImage


class QualitativeFigureMaker:
    COLUMN_TITLES: tuple[str, ...] = ("Original", "Measured", "Reconstructed", "Absolute error")
    LARGEST_SHOWN_ERROR: float = 0.1
    MISSING_PIXEL_COLOUR: str = "#eb6834"
    TEXT_COLOUR: str = "#0b0b0b"
    PANEL_WIDTH_IN_INCHES: float = 3.0
    RESOLUTION: int = 200

    def __init__(self, experiment_directory: Path) -> None:
        self.experiment_name: str = experiment_directory.name
        self.figures_directory: Path = experiment_directory / "figures"

    def make_figures(
        self,
        reconstructor: ImageReconstructor,
        evaluator: MaskedImageEvaluator,
        evaluations: list[ImageEvaluation],
    ) -> list[Path]:
        self.figures_directory.mkdir(exist_ok=True)
        return [
            self._make_figure(reconstructor, evaluator, evaluations, image)
            for image in self._select_middle_image_of_each_sequence(evaluator.images)
        ]

    @staticmethod
    def _select_middle_image_of_each_sequence(images: list[NamedImage]) -> list[NamedImage]:
        sequences: dict[str, list[NamedImage]] = {}
        for image in images:
            sequences.setdefault(image.sequence_name, []).append(image)
        return [members[len(members) // 2] for members in sequences.values()]

    def _make_figure(
        self,
        reconstructor: ImageReconstructor,
        evaluator: MaskedImageEvaluator,
        evaluations: list[ImageEvaluation],
        image: NamedImage,
    ) -> Path:
        psnr_per_pattern = {
            evaluation.pattern_name: evaluation.metrics.peak_signal_to_noise_ratio
            for evaluation in evaluations
            if evaluation.image_name == image.name
        }
        number_of_rows, number_of_columns = image.pixels.shape
        panel_height = self.PANEL_WIDTH_IN_INCHES * number_of_rows / number_of_columns
        figure = Figure(
            figsize=(
                self.PANEL_WIDTH_IN_INCHES * len(self.COLUMN_TITLES) + 0.6,
                (panel_height + 0.1) * len(psnr_per_pattern) + 1.6,
            ),
            layout="constrained",
        )
        all_axes = figure.subplots(len(psnr_per_pattern), len(self.COLUMN_TITLES))
        for row_axes, (pattern_name, psnr) in zip(all_axes, psnr_per_pattern.items(), strict=True):
            self._draw_row(row_axes, reconstructor, evaluator, image, pattern_name)
            row_axes[0].set_ylabel(
                f"{pattern_name.replace('_', ' ')}\n{psnr:.1f} dB", color=self.TEXT_COLOUR
            )
        for axes, column_title in zip(all_axes[0], self.COLUMN_TITLES, strict=True):
            axes.set_title(column_title, color=self.TEXT_COLOUR)
        figure.colorbar(
            all_axes[0, -1].images[0],
            ax=all_axes[:, -1],
            extend="max",
            shrink=0.4,
            label="Absolute error (relative height)",
        )
        figure.legend(
            handles=[Patch(color=self.MISSING_PIXEL_COLOUR, label="Missing pixels")],
            loc="outside lower center",
            frameon=False,
        )
        figure.suptitle(
            f"{self.experiment_name}\n{image.name} ({image.sequence_name}), "
            "PSNR on the missing pixels",
            color=self.TEXT_COLOUR,
        )
        figure_path = self.figures_directory / f"qualitative_example_{image.sequence_name}.png"
        figure.savefig(figure_path, dpi=self.RESOLUTION, facecolor="white")
        return figure_path

    def _draw_row(
        self,
        row_axes: numpy.ndarray,
        reconstructor: ImageReconstructor,
        evaluator: MaskedImageEvaluator,
        image: NamedImage,
        pattern_name: str,
    ) -> None:
        measured_image, missing_mask = evaluator.hide_missing_pixels(image, pattern_name)
        reconstructed_image = reconstructor.reconstruct(measured_image, missing_mask)
        self._draw_heights(row_axes[0], image.pixels)
        self._draw_heights(row_axes[1], numpy.ma.masked_array(measured_image, missing_mask))
        row_axes[1].set_facecolor(self.MISSING_PIXEL_COLOUR)
        self._draw_heights(row_axes[2], reconstructed_image)
        row_axes[3].imshow(
            numpy.abs(reconstructed_image - image.pixels),
            cmap="Blues",
            vmin=0.0,
            vmax=self.LARGEST_SHOWN_ERROR,
            interpolation="nearest",
        )
        for axes in row_axes:
            axes.set_xticks([])
            axes.set_yticks([])

    @staticmethod
    def _draw_heights(axes: Axes, heights: numpy.ndarray) -> None:
        axes.imshow(heights, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
