import logging
import os
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

from datasets.dataset_registry import DatasetRegistry
from experiment_tracking.compute_device_reader import ComputeDeviceReader
from experiment_tracking.experiment_directory_manager import (
    ExperimentDirectoryManager,
)
from experiment_tracking.experiment_identifier_maker import (
    ExperimentIdentifierMaker,
)
from experiment_tracking.run_information_recorder import (
    GitState,
    GitStateReader,
    RunInformationRecorder,
)
from experiment_tracking.validation_result_writer import ValidationResultWriter
from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    ExperimentConfigurationLoader,
)
from framework.image_reconstructor import ImageReconstructor
from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.missing_region_mask_maker import MissingRegionMaskMaker
from framework.reconstructor_trainer import ReconstructorTrainer
from framework.run_environment_paths import RunEnvironmentPaths
from framework.sequence_level_dataset_splitter import SequenceLevelDatasetSplitter
from framework.split_image_provider import NamedImage, SplitImageProvider
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from reconstructors.registered_reconstructors import (
    make_reconstructor_registry,
)

REPOSITORY_DIRECTORY: Path = Path(__file__).resolve().parent
SPLIT_PATH: Path = REPOSITORY_DIRECTORY / "data" / "splits" / "sequence_level_split.json"
DATASET_NAME: str = "epfl_sicm_images"
QUICK_RUN_TRAINING_IMAGES: int = 8
QUICK_RUN_VALIDATION_IMAGES: int = 3
logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


def parse_arguments() -> Namespace:
    argument_parser = ArgumentParser()
    argument_parser.add_argument("--configuration", type=Path, required=True)
    argument_parser.add_argument("--quick-run", action="store_true")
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
    reconstructor = make_reconstructor_registry().build_reconstructor(configuration)
    logger.info("Built %s.", type(reconstructor).__name__)
    dataset_source = DatasetRegistry().make_dataset_source(DATASET_NAME, paths.data_directory)
    split = SequenceLevelDatasetSplitter(dataset_source, SPLIT_PATH).load_verified_split()
    logger.info("The images match the frozen split.")
    device_reader = ComputeDeviceReader()
    recorder.record_data_and_device(
        split, device_reader.read_device_type(), device_reader.read_gpu_name()
    )
    image_provider = SplitImageProvider(dataset_source, split)
    mask_maker = MissingRegionMaskMaker(configuration.training.seed)
    validation_images = image_provider.load_images("validation")

    if isinstance(reconstructor, TrainableImageReconstructor):
        if (
            recorder.is_running_on_colab
            and not configuration.training.quick_run
            and device_reader.read_device_type() != "cuda"
        ):
            raise RuntimeError("Full training on Colab needs a GPU. Change the runtime type.")
        train_reconstructor(
            reconstructor,
            configuration,
            mask_maker,
            image_provider.load_images("train"),
            validation_images,
            experiment_directory,
        )

    if configuration.training.quick_run:
        validation_images = select_evenly_spaced(validation_images, QUICK_RUN_VALIDATION_IMAGES)
    evaluate_reconstructor(reconstructor, mask_maker, validation_images, experiment_directory)


def select_evenly_spaced(images: list[NamedImage], number_of_images: int) -> list[NamedImage]:
    number_of_selected_images = min(number_of_images, len(images))
    return [
        images[index * len(images) // number_of_selected_images]
        for index in range(number_of_selected_images)
    ]


def train_reconstructor(
    reconstructor: TrainableImageReconstructor,
    configuration: ExperimentConfiguration,
    mask_maker: MissingRegionMaskMaker,
    training_images: list[NamedImage],
    validation_images: list[NamedImage],
    experiment_directory: Path,
) -> None:
    if configuration.training.network_training is None:
        raise ValueError("A trainable method needs the network training settings.")
    if configuration.training.quick_run:
        training_images = select_evenly_spaced(training_images, QUICK_RUN_TRAINING_IMAGES)
    selection_images = select_evenly_spaced(
        validation_images, configuration.training.network_training.number_of_selection_images
    )
    selection_evaluator = MaskedImageEvaluator(
        selection_images, mask_maker, "checkpoint_selection", DATASET_NAME
    )
    best_model_path = experiment_directory / f"{experiment_directory.name}__best_model.keras"
    ReconstructorTrainer(configuration, mask_maker, selection_evaluator).train(
        reconstructor,
        training_images,
        best_model_path,
        experiment_directory / "training_history.csv",
    )
    reconstructor.load_best_model(best_model_path)
    logger.info("Loaded the best model from %s.", best_model_path.name)


def evaluate_reconstructor(
    reconstructor: ImageReconstructor,
    mask_maker: MissingRegionMaskMaker,
    validation_images: list[NamedImage],
    experiment_directory: Path,
) -> None:
    evaluations = MaskedImageEvaluator(
        validation_images, mask_maker, "development_evaluation", DATASET_NAME
    ).evaluate(reconstructor)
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


def main() -> int:
    arguments = parse_arguments()
    paths = RunEnvironmentPaths.from_arguments(arguments)
    configuration = ExperimentConfigurationLoader().load_configuration(arguments.configuration)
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
