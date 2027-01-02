import math
from torch import nn

from src.core.interfaces import BaseEncoder
from src.utils.transforms import symlog
from src.utils.initialization import (
    variance_scaled_trunc_normal_
)


class MLPEncoder(BaseEncoder):
    def __init__(
        self,
        input_shape,
        output_dim=None,
        hidden_dims=(256, 256),
        activation="silu",
        normalization="layer",
        symlog_inputs=False,
        initialization="default",
        fan="avg",
        init_scale=1.0,
        norm_eps=1e-5,
        bias=True
    ):
        super().__init__()

        self.input_shape = tuple(input_shape)
        self.symlog_inputs = symlog_inputs
        hidden_dims = tuple(hidden_dims)

        # 1. Validate input dimensions
        if len(self.input_shape) != 1:
            raise ValueError(
                "MLPEncoder requires 1D features."
            )

        if self.input_shape[0] <= 0:
            raise ValueError(
                "Input dimension must be positive."
            )

        if any(dim <= 0 for dim in hidden_dims):
            raise ValueError(
                "Hidden dimensions must be positive."
            )

        if output_dim is not None and output_dim <= 0:
            raise ValueError(
                "Output dimension must be positive."
            )

        # 2. Define supported activations
        activations = {
            "relu": nn.ReLU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
            "none": nn.Identity
        }

        # 3. Validate configuration
        if activation not in activations:
            raise ValueError(
                f"Unsupported activation: {activation}"
            )

        if normalization not in ("layer", "none"):
            raise ValueError(
                f"Unsupported normalization: {normalization}"
            )

        if initialization not in ("default", "trunc_normal"):
            raise ValueError(
                f"Unsupported initialization: {initialization}"
            )

        if fan not in ("in", "out", "avg"):
            raise ValueError(
                f"Unsupported fan mode: {fan}"
            )

        if not math.isfinite(init_scale) or init_scale < 0:
            raise ValueError(
                "init_scale must be finite and non-negative."
            )

        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError(
                "norm_eps must be finite and positive."
            )

        # 4. Build hidden layers
        layers = []
        input_dim = self.input_shape[0]

        for hidden_dim in hidden_dims:

            # Linear layer
            linear = nn.Linear(
                in_features=input_dim,
                out_features=hidden_dim,
                bias=bias
            )

            # Weight initialization
            if initialization == "trunc_normal":
                variance_scaled_trunc_normal_(
                    weight=linear.weight,
                    scale=init_scale,
                    fan=fan
                )

                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)

            layers.append(linear)

            # Normalization
            if normalization == "layer":
                layers.append(
                    nn.LayerNorm(
                        hidden_dim,
                        eps=norm_eps
                    )
                )

            # Activation
            layers.append(
                activations[activation]()
            )

            # Prepare next layer
            input_dim = hidden_dim

        # 5. Optional output projection
        if output_dim is not None:

            projection = nn.Linear(
                in_features=input_dim,
                out_features=output_dim
            )

            if initialization == "trunc_normal":
                variance_scaled_trunc_normal_(
                    weight=projection.weight,
                    scale=init_scale,
                    fan=fan
                )

                nn.init.zeros_(projection.bias)

            layers.append(projection)

            self._output_dim = output_dim

        else:
            self._output_dim = input_dim

        # 6. Construct network
        self.network = nn.Sequential(*layers)

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, observation):

        # Validate feature dimension
        if (
            observation.ndim < 1
            or observation.shape[-1] != self.input_shape[0]
        ):
            raise ValueError(
                f"Invalid MLPEncoder input shape: "
                f"{observation.shape}. "
                f"Expected [..., {self.input_shape[0]}]."
            )

        # Optional input transformation
        if self.symlog_inputs:
            observation = symlog(observation)

        return self.network(observation)