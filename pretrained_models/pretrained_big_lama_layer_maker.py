import warnings
from pathlib import Path

import keras
import torch
from keras import ops
from torch.jit._serialization import load, save


class PretrainedBigLamaLayer(keras.layers.TorchModuleWrapper):
    NUMBER_OF_COLOUR_CHANNELS: int = 3

    def _track_module_parameters(self) -> None:
        for parameter in self.module.parameters():
            parameter._is_param = True
        super()._track_module_parameters()

    def call(
        self, network_input: keras.KerasTensor, training: bool | None = None
    ) -> keras.KerasTensor:
        channels_first_input = ops.transpose(network_input, (0, 3, 1, 2))
        colour_image = ops.repeat(
            channels_first_input[:, :1], self.NUMBER_OF_COLOUR_CHANNELS, axis=1
        )
        missing_mask = channels_first_input[:, 1:]
        completed_colour_image = super().call(colour_image, missing_mask, training=training)
        completed_image = ops.mean(completed_colour_image, axis=1, keepdims=True)
        return ops.transpose(completed_image, (0, 2, 3, 1))

    def compute_output_spec(
        self, network_input: keras.KerasTensor, training: bool | None = None
    ) -> keras.KerasTensor:
        return keras.KerasTensor((*network_input.shape[:3], 1), dtype="float32")


class PretrainedBigLamaLayerMaker:
    def make_layer(self, weight_path: Path) -> PretrainedBigLamaLayer:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            torch_module: torch.nn.Module = load(str(weight_path), map_location="cpu")
        return PretrainedBigLamaLayer(torch_module)

    def save_layer(self, layer: PretrainedBigLamaLayer, weight_path: Path) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            save(layer.module, str(weight_path))
