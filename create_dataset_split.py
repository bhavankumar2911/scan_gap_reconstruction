from argparse import ArgumentParser
from pathlib import Path

from datasets.dataset_registry import DatasetRegistry
from framework.run_environment_paths import RunEnvironmentPaths
from framework.sequence_level_dataset_splitter import SequenceLevelDatasetSplitter

REPOSITORY_DIRECTORY: Path = Path(__file__).resolve().parent


def main() -> None:
    argument_parser = ArgumentParser()
    RunEnvironmentPaths.add_arguments(argument_parser, REPOSITORY_DIRECTORY)
    paths = RunEnvironmentPaths.from_arguments(argument_parser.parse_args())
    dataset_source = DatasetRegistry().make_dataset_source("epfl_sicm_images", paths.data_directory)
    split_path = REPOSITORY_DIRECTORY / "data" / "splits" / "sequence_level_split.json"
    split = SequenceLevelDatasetSplitter(dataset_source, split_path).create_split()
    for part_name, sequences in split.parts.items():
        print(f"{part_name}: {sum(map(len, sequences.values()))} images")
        for sequence_name, image_names in sequences.items():
            print(f"    {sequence_name}: {len(image_names)}")
    print(f"Fingerprint: {split.fingerprint}")


if __name__ == "__main__":
    main()
