import os
import sys
from argparse import ArgumentParser
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

from framework.experiment_configuration_loader import ExperimentConfigurationLoader
from framework.experiment_data_provider import ExperimentDataProvider
from framework.run_environment_paths import RunEnvironmentPaths
from reconstructors.registered_reconstructors import make_reconstructor_registry
from verification.experiment_verifier import ExperimentVerifier

REPOSITORY_DIRECTORY: Path = Path(__file__).resolve().parent
SPLIT_PATH: Path = REPOSITORY_DIRECTORY / "data" / "splits" / "sequence_level_split.json"


def main() -> int:
    argument_parser = ArgumentParser()
    argument_parser.add_argument("--experiment-id", required=True)
    RunEnvironmentPaths.add_arguments(argument_parser, REPOSITORY_DIRECTORY)
    arguments = argument_parser.parse_args()
    paths = RunEnvironmentPaths.from_arguments(arguments)
    experiment_directory = paths.experiments_directory / arguments.experiment_id
    configuration = ExperimentConfigurationLoader().load_configuration(
        experiment_directory / "configuration.yaml"
    )
    data_provider = ExperimentDataProvider(paths.data_directory, SPLIT_PATH, configuration)
    report = ExperimentVerifier(
        paths.experiments_directory, make_reconstructor_registry(paths)
    ).verify(experiment_directory, data_provider.make_validation_evaluator())
    for check in report.checks:
        print(f"{'PASS' if check.has_passed else 'FAIL'}: {check.name} ({check.reason})")
    print(f"Verdict: {report.verdict}")
    return 0 if report.verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
