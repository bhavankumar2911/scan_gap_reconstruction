import logging
import os
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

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
from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    ExperimentConfigurationLoader,
)
from framework.run_environment_paths import RunEnvironmentPaths
from reconstructors.registered_reconstructors import (
    make_reconstructor_registry,
)

REPOSITORY_DIRECTORY: Path = Path(__file__).resolve().parent
logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


def parse_arguments() -> Namespace:
    argument_parser = ArgumentParser()
    argument_parser.add_argument("--configuration", type=Path, required=True)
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


def run_experiment_stages(configuration: ExperimentConfiguration) -> str:
    reconstructor = make_reconstructor_registry().build_reconstructor(configuration)
    logger.info("Built %s.", type(reconstructor).__name__)
    logger.warning("Evaluation is not implemented yet, so no metrics were calculated.")
    return "stopped_before_evaluation"


def main() -> int:
    arguments = parse_arguments()
    paths = RunEnvironmentPaths.from_arguments(arguments)
    configuration = ExperimentConfigurationLoader().load_configuration(arguments.configuration)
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
        status = run_experiment_stages(configuration)
    except BaseException:
        logger.exception("The experiment failed.")
        recorder.record_end("failed", datetime.now().astimezone())
        return 1

    recorder.record_end(status, datetime.now().astimezone())
    print(experiment_identifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
