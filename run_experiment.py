import logging
import os
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

from experiment_tracking.compute_device_reader import ComputeDeviceReader
from experiment_tracking.experiment_directory_manager import (
    ExperimentDirectoryManager,
)
from experiment_tracking.experiment_identifier_maker import (
    ExperimentIdentifierMaker,
)
from experiment_tracking.qualitative_figure_maker import QualitativeFigureMaker
from experiment_tracking.run_information_recorder import (
    GitState,
    GitStateReader,
    RunInformationRecorder,
)
from experiment_tracking.upstream_experiment_finder import UpstreamExperimentFinder
from experiment_tracking.validation_result_writer import ValidationResultWriter
from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    ExperimentConfigurationLoader,
)
from framework.experiment_data_provider import ExperimentDataProvider
from framework.image_reconstructor import ImageReconstructor
from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.reconstructor_trainer import ReconstructorTrainer
from framework.run_environment_paths import RunEnvironmentPaths
from framework.sequence_level_split_loader import SequenceLevelSplitLoader
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from reconstructors.registered_reconstructors import (
    make_reconstructor_registry,
)
from verification.experiment_verifier import ExperimentVerifier

REPOSITORY_DIRECTORY: Path = Path(__file__).resolve().parent
SPLIT_PATH: Path = REPOSITORY_DIRECTORY / "data" / "splits" / "sequence_level_split.json"
logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


def parse_arguments() -> Namespace:
    argument_parser = ArgumentParser()
    argument_parser.add_argument("--configuration", type=Path, required=True)
    argument_parser.add_argument("--quick-run", action="store_true")
    argument_parser.add_argument("--deep-reconstructor-experiment-id")
    RunEnvironmentPaths.add_arguments(argument_parser, REPOSITORY_DIRECTORY)
    return argument_parser.parse_args()


def start_logging(experiment_directory: Path) -> None:
    logger.setLevel(logging.INFO)
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(experiment_directory / "run_log.txt", encoding="utf-8"),
    ):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)


def warn_if_not_reportable(git_state: GitState) -> None:
    if git_state.commit is None:
        logger.warning("No git commit was found, so this experiment is not reportable.")
    elif not git_state.is_clean_checkout:
        logger.warning("There are uncommitted changes, so this experiment is not reportable.")


def run_experiment_stages(
    configuration: ExperimentConfiguration,
    paths: RunEnvironmentPaths,
    experiment_directory: Path,
    recorder: RunInformationRecorder,
) -> None:
    device_reader = ComputeDeviceReader()
    device_type = device_reader.read_device_type()
    data_provider = ExperimentDataProvider(paths.data_directory, SPLIT_PATH, configuration)
    logger.info("The images match the frozen split.")
    recorder.record_data_and_device(
        data_provider.DATASET_NAME,
        data_provider.split,
        device_type,
        device_reader.read_gpu_name(),
    )
    registry = make_reconstructor_registry(paths)
    reconstructor = registry.build_reconstructor(configuration)
    logger.info("Built %s.", type(reconstructor).__name__)

    if isinstance(reconstructor, TrainableImageReconstructor):
        if (
            recorder.is_running_in_cloud
            and not configuration.training.quick_run
            and device_type != "cuda"
        ):
            raise RuntimeError("Full training needs a GPU. Change the runtime type or accelerator.")
        train_reconstructor(
            reconstructor, configuration, data_provider, experiment_directory, recorder
        )

    validation_evaluator = data_provider.make_validation_evaluator()
    evaluate_reconstructor(reconstructor, validation_evaluator, experiment_directory)
    report = ExperimentVerifier(registry).verify(
        experiment_directory, validation_evaluator
    )
    for check in report.checks:
        logger.info(
            "%s: %s (%s)", "PASS" if check.has_passed else "FAIL", check.name, check.reason
        )
    logger.info("Verification verdict: %s", report.verdict)


def train_reconstructor(
    reconstructor: TrainableImageReconstructor,
    configuration: ExperimentConfiguration,
    data_provider: ExperimentDataProvider,
    experiment_directory: Path,
    recorder: RunInformationRecorder,
) -> None:
    if configuration.training.network_training is None:
        raise ValueError("A trainable method needs the network training settings.")
    best_model_path = experiment_directory / (
        f"{experiment_directory.name}__best_model{reconstructor.BEST_MODEL_FILE_SUFFIX}"
    )
    number_of_monitored_images = configuration.training.network_training.number_of_selection_images
    upstream_checksum_before_training = reconstructor.calculate_upstream_weights_checksum()
    ReconstructorTrainer(
        configuration,
        data_provider.mask_maker,
        data_provider.make_training_monitoring_evaluator(number_of_monitored_images),
        data_provider.make_selection_evaluator(number_of_monitored_images),
    ).train(
        reconstructor,
        data_provider.load_training_images(),
        best_model_path,
        experiment_directory / "training_history.csv",
    )
    recorder.record_training_result(
        reconstructor.BEST_MODEL_FILE_SUFFIX,
        upstream_checksum_before_training,
        reconstructor.calculate_upstream_weights_checksum(),
    )
    reconstructor.load_best_model(best_model_path)
    logger.info("Loaded the best model from %s.", best_model_path.name)


def evaluate_reconstructor(
    reconstructor: ImageReconstructor,
    validation_evaluator: MaskedImageEvaluator,
    experiment_directory: Path,
) -> None:
    evaluations = validation_evaluator.evaluate(reconstructor)
    result_writer = ValidationResultWriter(experiment_directory)
    result_writer.write_metrics_per_image(evaluations)
    for summary_row in result_writer.write_summary(evaluations):
        logger.info(
            "Validation %s %s: PSNR %.2f dB, SSIM %.4f, spectrum error %.4f",
            summary_row["grouping"],
            summary_row["group_name"],
            summary_row["peak_signal_to_noise_ratio"],
            summary_row["structural_similarity"],
            summary_row["logarithmic_power_spectrum_error"],
        )
    figure_paths = QualitativeFigureMaker(experiment_directory).make_figures(
        reconstructor, validation_evaluator, evaluations
    )
    logger.info("Saved %d qualitative figures.", len(figure_paths))


def main() -> int:
    arguments = parse_arguments()
    paths = RunEnvironmentPaths.from_arguments(arguments)
    configuration = ExperimentConfigurationLoader().load_configuration(arguments.configuration)
    upstream_finder = UpstreamExperimentFinder(
        paths.experiments_directory, SequenceLevelSplitLoader(SPLIT_PATH).load_split().fingerprint
    )
    if arguments.deep_reconstructor_experiment_id:
        configuration = configuration.use_deep_reconstructor_experiment(
            arguments.deep_reconstructor_experiment_id
        )
    elif configuration.upstream.get("deep_reconstructor_experiment_id", "") is None:
        configuration = configuration.use_deep_reconstructor_experiment(
            upstream_finder.find_newest_passed_experiment(
                configuration.upstream["deep_reconstructor_configuration"]
            )
        )
    if configuration.upstream:
        upstream_finder.check_that_experiment_used_current_split(
            configuration.upstream["deep_reconstructor_experiment_id"]
        )
    if arguments.quick_run or configuration.training.quick_run:
        configuration = configuration.make_quick_variant()
    git_state = GitStateReader(REPOSITORY_DIRECTORY).read_git_state()
    start_time = datetime.now().astimezone()
    experiment_identifier = ExperimentIdentifierMaker().make_identifier(configuration, start_time)
    experiment_directory = ExperimentDirectoryManager(
        paths.experiments_directory
    ).create_experiment_directory(experiment_identifier, configuration)
    start_logging(experiment_directory)
    recorder = RunInformationRecorder(experiment_directory)
    recorder.record_start(
        experiment_identifier, arguments.configuration, configuration, paths, git_state, start_time
    )
    logger.info("Experiment folder: %s", experiment_directory)
    warn_if_not_reportable(git_state)

    try:
        run_experiment_stages(configuration, paths, experiment_directory, recorder)
    except BaseException:
        logger.exception("The experiment failed.")
        recorder.record_end("failed", datetime.now().astimezone())
        return 1

    recorder.record_end("finished", datetime.now().astimezone())
    print(experiment_identifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
