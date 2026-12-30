import logging
from pathlib import Path

import keras
import numpy

from framework.experiment_configuration_loader import (
    ExperimentConfiguration,
    NetworkTrainingConfiguration,
)
from framework.masked_image_evaluator import MaskedImageEvaluator
from framework.masked_training_image_dataset import MaskedTrainingImageDataset
from framework.missing_region_mask_maker import MissingRegionMaskMaker
from framework.split_image_provider import NamedImage
from framework.trainable_image_reconstructor import TrainableImageReconstructor
from framework.training_callbacks import (
    SELECTION_SCORE_NAME,
    BestModelSavingCallback,
    EpochLoggingCallback,
    TrainingAndValidationMetricsCallback,
    TrainingHistoryCallback,
)
from framework.training_loss_terms import LossTermMetric, TrainingLossCombiner

logger: logging.Logger = logging.getLogger("scan_gap_reconstruction")


class ReconstructorTrainer:
    def __init__(
        self,
        configuration: ExperimentConfiguration,
        mask_maker: MissingRegionMaskMaker,
        training_evaluator: MaskedImageEvaluator,
        validation_evaluator: MaskedImageEvaluator,
    ) -> None:
        if configuration.training.network_training is None:
            raise ValueError("A trainable method needs the network training settings.")
        self.settings: NetworkTrainingConfiguration = configuration.training.network_training
        self.seed: int = configuration.training.seed
        self.loss_weights: dict[str, float] = configuration.loss
        self.mask_maker: MissingRegionMaskMaker = mask_maker
        self.training_evaluator: MaskedImageEvaluator = training_evaluator
        self.validation_evaluator: MaskedImageEvaluator = validation_evaluator

    def train(
        self,
        reconstructor: TrainableImageReconstructor,
        training_images: list[NamedImage],
        best_model_path: Path,
        training_history_path: Path,
    ) -> None:
        training_dataset = MaskedTrainingImageDataset(
            training_images,
            self.mask_maker,
            reconstructor.make_network_input,
            self.settings.batch_size,
            self.settings.crop_size,
            self.settings.crops_per_image,
            self.seed,
        )
        self._check_single_training_step(reconstructor.model, training_dataset)
        self._compile(reconstructor.model)
        logger.info(
            "Training on %d images, %d batches per epoch.",
            len(training_images),
            len(training_dataset),
        )
        callbacks = self._make_callbacks(reconstructor, best_model_path, training_history_path)
        reconstructor.model.fit(
            training_dataset,
            epochs=self.settings.maximum_epochs,
            shuffle=False,
            verbose=0,
            callbacks=callbacks,
        )

    def _compile(self, model: keras.Model) -> None:
        model.compile(
            optimizer=keras.optimizers.Adam(self.settings.learning_rate),
            loss=TrainingLossCombiner(self.loss_weights),
            metrics=[LossTermMetric(term_name) for term_name in self.loss_weights],
        )

    def _check_single_training_step(
        self, model: keras.Model, training_dataset: MaskedTrainingImageDataset
    ) -> None:
        network_inputs, targets = training_dataset[0]
        starting_weights = model.get_weights()
        predicted_images = model.predict_on_batch(network_inputs)
        if predicted_images.shape != (*targets.shape[:3], 1):
            raise ValueError("The network output does not have the size of the training crops.")
        self._compile(model)
        loss = model.train_on_batch(network_inputs, targets, return_dict=True)["loss"]
        if not numpy.isfinite(loss) or not all(
            numpy.isfinite(weights).all() for weights in model.get_weights()
        ):
            raise ValueError("The first training step gave values that are not finite.")
        model.set_weights(starting_weights)
        logger.info("The training step check passed.")

    def _make_callbacks(
        self,
        reconstructor: TrainableImageReconstructor,
        best_model_path: Path,
        training_history_path: Path,
    ) -> list[keras.callbacks.Callback]:
        monitored_value = {"monitor": SELECTION_SCORE_NAME, "mode": "max"}
        metrics_callback = TrainingAndValidationMetricsCallback(
            reconstructor, self.training_evaluator, self.validation_evaluator
        )
        history_callback = TrainingHistoryCallback(training_history_path, list(self.loss_weights))
        logging_callback = EpochLoggingCallback()
        score_to_beat = float("-inf")
        if reconstructor.HAS_PRETRAINED_STARTING_WEIGHTS:
            starting_metrics = metrics_callback.calculate_metrics_of_both_sets()
            score_to_beat = starting_metrics[SELECTION_SCORE_NAME]
            reconstructor.save_best_model(best_model_path)
            history_callback.write_row(0, starting_metrics)
            logging_callback.log_epoch(0, starting_metrics)
        return [
            metrics_callback,
            keras.callbacks.ReduceLROnPlateau(
                **monitored_value,
                factor=self.settings.learning_rate_reduction_factor,
                patience=self.settings.learning_rate_patience,
                min_delta=0.0,
                min_lr=self.settings.minimum_learning_rate,
            ),
            BestModelSavingCallback(reconstructor, best_model_path, score_to_beat),
            history_callback,
            logging_callback,
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.EarlyStopping(
                **monitored_value,
                patience=self.settings.early_stopping_patience,
                baseline=score_to_beat,
            ),
        ]
