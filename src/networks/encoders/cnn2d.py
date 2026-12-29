import os
import torch.nn as nn

from src.core.interfaces import BaseEncoder

current_path = os.path.relpath(__name__)

class CNN2DEncoder(BaseEncoder):
    def __init__(
            self,
            input_shape,
            output_dim,
            channels=(32,64,64, 64)
    ):
        super().__init__()

        self.input_shape = tuple(input_shape)

        if len(self.input_shape) != 3:

            raise ValueError(
                f"File: {current_path}: ",
                "CNN2DEncoder requires (C, H, W)."
            )

        if not channels:
            raise ValueError(
                f"File: {current_path}: ",
                "At least one convolutional layer is required."
            )

        self._output_dim = output_dim

        input_channels, height, width = (self.input_shape)

        layers = []

        for output_channels in channels:
            layers.append(
                nn.Conv2d(
                    in_channels=input_channels,
                    out_channels=output_channels,
                    kernel_size=3, 
                    stride=2,
                    padding=1
                )
            )

            layers.append(nn.ReLU())

            input_channels = output_channels
            height = (height+1)//2
            width = (width+1)//2

        self.cnn = nn.Sequential(*layers)

        flattened_dim = (
            input_channels * height * width
        )

        self.projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flattened_dim, output_dim)
        )


    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, observation):
        if tuple(observation.shape[1:]) != (
            self.input_shape
        ):

            raise ValueError(
                f"File: {current_path}: ",
                "Invalid CNN2DEncoder input shape."
            )

        features = self.cnn(observation)
        features = self.projection(features)

        return features