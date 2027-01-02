import os
from torch import nn
from src.core.interfaces import BaseEncoder

current_path = os.path.relpath(__name__)

class MLPEncoder(BaseEncoder):
    def __init__(
            self,
            input_shape,
            output_dim,
            hidden_dims=(256, 256)
    ):
        super().__init__()
        self.input_shape = tuple(input_shape)
        if len(self.input_shape) != 1:
            raise ValueError(
                f"File: {current_path}: ",
                "MLPEncoder requires 1D features."
            )

        self._output_dim = output_dim

        layers = []

        input_dim = self.input_shape[0]

        for hidden_dim in hidden_dims:
            layers.append(
                nn.Linear(input_dim, hidden_dim)
            )

            layers.append(
                nn.LayerNorm(hidden_dim)
            )

            layers.append(
                nn.SiLU()
            )

            input_dim = hidden_dim

        layers.append(
            nn.Linear(input_dim, output_dim)
        )

        self.network = nn.Sequential(*layers)

    @property
    def output_dim(self):
        return self._output_dim


    def forward(self, observation):
        if observation.ndim != 2 or (
            observation.shape[1] != self.input_shape[0]
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid MLPEncoder input shape."
            )

        return self.network(observation)