import torch

from src.core.interfaces import BaseFusion
from src.networks.fusion.utils import (
    validate_input_dims,
    validate_features
)

class ConcatFusion(BaseFusion):
    def __init__(self, input_dims):
        super().__init__()

        self.input_dims = validate_input_dims(
            input_dims=input_dims
        )

        self._output_dim = sum(
            self.input_dims.values()
        )

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, features):
        validate_features(
            features=features,
            input_dims= self.input_dims
        )

        tensors = [
            features[name]
            for name in self.input_dims
        ]

        return torch.cat(
            tensors=tensors,
            dim=-1
        )