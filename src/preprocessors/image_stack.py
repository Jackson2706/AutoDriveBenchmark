from src.core.interfaces import BasePreprocessor

from src.preprocessors.utils import (
    check_input_shape,
    validate_scale,
    image_dimensions,
    to_btchw
)


class ImageStackPreprocessor(BasePreprocessor):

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

        t, c, h, w = image_dimensions(
            self.input_shape,
            self.layout
        )

        self._output_shape = (
            t * c, h, w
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

        b, t, c, h, w = observation.shape

        observation = observation.reshape(
            b, t * c, h, w
        )

        return (
            observation.float() / self.pixel_scale
        )