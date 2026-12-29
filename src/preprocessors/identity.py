from src.core.interfaces import BasePreprocessor

from src.preprocessors.utils import check_input_shape


class IdentityPreprocessor(BasePreprocessor):

    def __init__(self, input_shape):

        super().__init__()

        self.input_shape = tuple(input_shape)

    @property
    def output_shape(self):

        return self.input_shape

    def forward(self, observation):

        check_input_shape(
            observation,
            self.input_shape
        )

        return observation.float()