import os

from src.core.interfaces import BaseEncoder

current_path = os.path.relpath(__name__)

class IdentityEncoder(BaseEncoder):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = tuple(input_shape)

        if len(self.input_shape) != 1:
            raise ValueError(
                f"File: {current_path}: ",
                "IdentityEncoder requires 1D features."
            )
        self._output_dim = self.input_shape[0]

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, observation):
        if observation.ndim != 2 or (
            observation.shape[1] != self.output_dim
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid IdentityEncoder input shape."
            )

        return observation