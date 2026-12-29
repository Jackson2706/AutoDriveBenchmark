import math

from src.core.interfaces import BasePreprocessor

from src.preprocessors.utils import (
    check_input_shape,
    validate_scale
)


class FlattenPreprocessor(BasePreprocessor):

    def __init__(self, input_shape, scale=1.0):

        super().__init__()

        self.input_shape = tuple(input_shape)

        self.scale = validate_scale(scale)

        self._output_shape = (
            math.prod(self.input_shape),
        )

    @property
    def output_shape(self):

        return self._output_shape

    def forward(self, observation):

        check_input_shape(
            observation,
            self.input_shape
        )

        batch_size = observation.shape[0]

        observation = observation.float()

        observation = observation.reshape(
            batch_size,
            self.output_shape[0]
        )

        return observation / self.scale