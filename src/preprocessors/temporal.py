from src.core.interfaces import BasePreprocessor

from src.preprocessors.utils import (
    check_input_shape,
    validate_scale,
    image_dimensions,
    to_btchw
)


class TemporalPreprocessor(BasePreprocessor):

    def __init__(
        self,
        input_shape,
        layout,
        pixel_scale
    ):

        super().__init__()

        self.input_shape = tuple(input_shape)

        self.layout = layout

        self.pixel_scale = validate_scale(
            pixel_scale
        )

        self._output_shape = image_dimensions(
            self.input_shape,
            self.layout
        )

    @property
    def output_shape(self):

        return self._output_shape

    def forward(self, observation):

        check_input_shape(
            observation,
            self.input_shape
        )

        observation = to_btchw(
            observation,
            self.layout
        )

        return (
            observation.float() / self.pixel_scale
        )