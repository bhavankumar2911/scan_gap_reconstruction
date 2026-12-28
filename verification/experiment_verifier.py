import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    ExperimentConfigurationLoader,
)
from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.reconstructor_registry import ReconstructorRegistry
from verification.acceptance_criteria import ACCEPTANCE_CRITERIA_PER_RECONSTRUCTOR


@dataclass(frozen=True)
class VerificationCheck:
    name: str
    has_passed: bool
    reason: str


@dataclass(frozen=True)
class ExperimentVerificationReport:
    experiment_id: str
    verdict: str
    checks: list[VerificationCheck]


class ExperimentVerifier:
    LARGEST_PSNR_DIFFERENCE: float = 0.05
    NUMBER_OF_IMAGES_TO_REPEAT: int = 5

    def __init__(self, experiments_directory: Path, registry: ReconstructorRegistry) -> None:
        self.experiments_directory: Path = experiments_directory
        self.registry: ReconstructorRegistry = registry

    def verify(
        self, experiment_directory: Path, validation_evaluator: MaskedImageEvaluator
    ) -> ExperimentVerificationReport:
        configuration = ExperimentConfigurationLoader().load_configuration(
            experiment_directory / "configuration.yaml"
        )
        checks = [
            self._check_that_metrics_are_complete(experiment_directory, validation_evaluator),
            self._check_that_saved_model_repeats_results(
                configuration, experiment_directory, validation_evaluator
            ),
        ]
        if configuration.upstream:
            checks.append(self._check_that_upstream_weights_are_unchanged(experiment_directory))
        if not configuration.training.quick_run:
            checks.extend(self._check_acceptance_criteria(configuration, experiment_directory))
        has_passed = all(check.has_passed for check in checks)
        report = ExperimentVerificationReport(
            experiment_directory.name, "PASS" if has_passed else "FAIL", checks
        )
        (experiment_directory / "verification_report.json").write_text(
            json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8"
        )
        return report

    def _check_that_metrics_are_complete(
        self, experiment_directory: Path, validation_evaluator: MaskedImageEvaluator
    ) -> VerificationCheck:
        saved_scores = self._read_saved_scores(experiment_directory)
        expected_keys = {
            (image.name, pattern_name)
            for image in validation_evaluator.images
            for pattern_name in validation_evaluator.mask_maker.pattern_names
        }
        return VerificationCheck(
            "metrics are complete",
            set(saved_scores) == expected_keys,
            f"{len(saved_scores)} of {len(expected_keys)} reconstructions were scored",
        )

    def _check_that_saved_model_repeats_results(
        self,
        configuration: ExperimentConfiguration,
        experiment_directory: Path,
        validation_evaluator: MaskedImageEvaluator,
    ) -> VerificationCheck:
        name = "saved model repeats the results and keeps the guarantees"
        reconstructor = self.registry.restore_reconstructor(configuration, experiment_directory)
        images = validation_evaluator.images
        image_step = max(1, len(images) // self.NUMBER_OF_IMAGES_TO_REPEAT)
        repeating_evaluator = MaskedImageEvaluator(
            images[::image_step],
            validation_evaluator.mask_maker,
            validation_evaluator.mask_purpose,
            validation_evaluator.dataset_name,
        )
        try:
            evaluations = repeating_evaluator.evaluate(reconstructor)
        except ValueError as error:
            return VerificationCheck(name, False, str(error))
        saved_scores = self._read_saved_scores(experiment_directory)
        largest_difference = max(
            abs(
                evaluation.metrics.peak_signal_to_noise_ratio
                - saved_scores.get((evaluation.image_name, evaluation.pattern_name), float("inf"))
            )
            for evaluation in evaluations
        )
        return VerificationCheck(
            name,
            largest_difference <= self.LARGEST_PSNR_DIFFERENCE,
            f"the largest PSNR difference is {largest_difference:.4f} dB",
        )

    @staticmethod
    def _check_that_upstream_weights_are_unchanged(experiment_directory: Path) -> VerificationCheck:
        information = json.loads((experiment_directory / "run_information.json").read_text())
        checksum_before = information.get("upstream_weights_checksum_before_training")
        checksum_after = information.get("upstream_weights_checksum_after_training")
        return VerificationCheck(
            "frozen upstream weights are unchanged",
            checksum_before is not None and checksum_before == checksum_after,
            "the checksums before and after training were compared",
        )

    def _check_acceptance_criteria(
        self, configuration: ExperimentConfiguration, experiment_directory: Path
    ) -> list[VerificationCheck]:
        criteria = ACCEPTANCE_CRITERIA_PER_RECONSTRUCTOR[configuration.reconstructor]
        psnr = self._calculate_mean_psnr(experiment_directory)
        checks = [
            VerificationCheck(
                "validation PSNR is high enough",
                psnr >= criteria.lowest_accepted_psnr,
                f"{psnr:.2f} dB, at least {criteria.lowest_accepted_psnr:.2f} dB is needed",
            )
        ]
        if criteria.must_reach_deep_reconstructor_psnr:
            upstream_identifier = configuration.upstream["deep_reconstructor_experiment_id"]
            upstream_psnr = self._calculate_mean_psnr(
                self.experiments_directory / upstream_identifier
            )
            checks.append(
                VerificationCheck(
                    "fusion is at least as good as its deep reconstructor",
                    psnr >= upstream_psnr,
                    f"{psnr:.2f} dB compared with {upstream_psnr:.2f} dB",
                )
            )
        return checks

    def _calculate_mean_psnr(self, experiment_directory: Path) -> float:
        saved_scores = self._read_saved_scores(experiment_directory)
        return sum(saved_scores.values()) / len(saved_scores)

    @staticmethod
    def _read_saved_scores(experiment_directory: Path) -> dict[tuple[str, str], float]:
        metrics_path = experiment_directory / "validation_metrics_per_image.csv"
        with metrics_path.open(newline="", encoding="utf-8") as file:
            return {
                (row["image_name"], row["pattern_name"]): float(row["peak_signal_to_noise_ratio"])
                for row in csv.DictReader(file)
            }
