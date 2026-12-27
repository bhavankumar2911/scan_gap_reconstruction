from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunEnvironmentPaths:
    data_directory: Path
    experiments_directory: Path
    comparisons_directory: Path
    pretrained_weights_directory: Path

    @staticmethod
    def add_arguments(argument_parser: ArgumentParser, repository_directory: Path) -> None:
        default_directories = {
            "--data-directory": repository_directory / "data",
            "--experiments-directory": repository_directory / "experiments",
            "--comparisons-directory": repository_directory / "comparisons",
            "--pretrained-weights-directory": repository_directory / "data" / "pretrained_weights",
        }
        for argument_name, default_directory in default_directories.items():
            argument_parser.add_argument(argument_name, type=Path, default=default_directory)

    @classmethod
    def from_arguments(cls, arguments: Namespace) -> "RunEnvironmentPaths":
        return cls(
            data_directory=arguments.data_directory.resolve(),
            experiments_directory=arguments.experiments_directory.resolve(),
            comparisons_directory=arguments.comparisons_directory.resolve(),
            pretrained_weights_directory=arguments.pretrained_weights_directory.resolve(),
        )

    def to_dictionary(self) -> dict[str, str]:
        return {name: str(directory) for name, directory in vars(self).items()}
