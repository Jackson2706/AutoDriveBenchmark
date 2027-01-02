import os
import torch.nn as nn
import math

from src.core.interfaces import BaseEncoder
from src.networks.layers.padding import SamePad2d
from src.networks.layers.normalization import (
    ChannelLayerNorm2d
)
from src.utils.initialization import (
    variance_scaled_trunc_normal_
)
current_path = os.path.relpath(__name__)

class CNN2DEncoder(BaseEncoder):
    def __init__(
        self,
        input_shape,
        output_dim=None,
        channels=(32, 64, 64, 64),
        kernel_size=3,
        stride=2,
        padding=1,
        activation="relu",
        normalization="none",
        center_inputs=False,
        initialization="default",
        fan="avg",
        init_scale=1.0,
        norm_eps=1e-5,
        bias=True,
        flatten_layout="chw"
    ):
        super().__init__()

        self.input_shape = tuple(input_shape)
        self.flatten_layout = flatten_layout
        self.center_inputs = center_inputs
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
        input_channels, height, width = self.input_shape

        for output_channels in channels:
            if padding == "same":
                layers.append(
                    SamePad2d(
                        kernel_size=kernel_size,
                        stride=stride
                    )
                )
                conv_padding = 0

            else:
                conv_padding = padding
            
            conv = nn.Conv2d(
                in_channels=input_channels,
                out_channels=output_channels,
                kernel_size=kernel_size, 
                stride=stride,
                padding=conv_padding,
                bias=bias
            )

            if initialization == "trunc_normal":
                variance_scaled_trunc_normal_(
                    weight=conv.weight,
                    scale=init_scale,
                    fan=fan
                )
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)

            layers.append(conv)

            if normalization == "layer":
                layers.append(
                    ChannelLayerNorm2d(
                        channels=output_channels,
                        eps=norm_eps
                    )
                )

            activations = {
                "relu": nn.ReLU,
                "silu": nn.SiLU,
                "tanh": nn.Tanh,
                "none": nn.Identity
            }
            layers.append(activations[activation]())

            if padding == "same":
                height = math.ceil(height/stride)
                width = math.ceil(width/stride)

            else:
                height = (
                    height + 2 *padding - kernel_size
                ) // stride + 1
                width = (
                    width + 2 * padding - kernel_size
                ) // stride + 1

            if height <= 0 or width <= 0:
                raise ValueError(
                    f"File: {current_path}: ",
                    "Convolution produces invalid spatial dimensions."
                )

            input_channels = output_channels

        self.cnn = nn.Sequential(*layers)

        flattened_dim = (
            input_channels * height * width
        )

        self.feature_shape = (
            input_channels,
            height,
            width
        )

        if output_dim is None:
            self.projection = nn.Identity()
            self._output_dim = flattened_dim

        else:
            self.projection = nn.Linear(
                flattened_dim,
                output_dim
            )

            self._output_dim = output_dim

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, observation):
        
        if (
            observation.ndim < 3
            or tuple(observation.shape[-3:])
            != self.input_shape
        ):
            raise ValueError(
                f"Invalid CNN2DEncoder input shape: "
                f"{observation.shape}. "
                f"Expected [..., {self.input_shape}]."
            )

        # Preserve leading dimensions
        batch_dims = observation.shape[:-3]

        # Combine leading dimensions
        x = observation.reshape(
            -1,
            *self.input_shape
        )

        # Center normalized images
        if self.center_inputs:
            x = x - 0.5

        # Convolutional feature extraction
        x = self.cnn(x)

        # Optional channel-last flattening
        if self.flatten_layout == "hwc":
            x = x.permute(0, 2, 3, 1)

        # Flatten spatial features
        x = x.flatten(start_dim=1)

        # Optional output projection
        x = self.projection(x)

        # Restore leading dimensions
        return x.reshape(
            *batch_dims,
            self._output_dim
        )