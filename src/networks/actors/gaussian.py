import math
import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import Box
import os

from src.core.interfaces import BaseActor
from src.networks.encoders.mlp import MLPEncoder
from src.networks.distributions.gaussian import GaussianDistribution

current_path = os.path.relpath(__name__)

class GaussianActor(BaseActor):
    distribution_class = GaussianDistribution

    def __init__(
            self,
            input_dim,
            action_space,
            hidden_dims = (256, 256),
            state_dependent_std=False,
            log_std_init=0.0,
            log_std_min=-20.0,
            log_std_max=2.0
    ):
        super().__init__()

        if not isinstance(action_space, Box):
            raise TypeError(
                f"File: {current_path}: ",
                "GaussianActor requires a Box action space."
            )

        if len(action_space.shape) != 1:
            raise ValueError(
                f"File: {current_path}: ",
                "GaussianActor requires a 1D action space."
            )

        if action_space.dtype != np.dtype(np.float32):
            raise TypeError(
                f"File: {current_path}: ",
                "Initial implementation requires float32 actions."
            )


        self.input_dim = input_dim
        self.action_dim = action_space.shape[0]

        self.state_dependent_std = state_dependent_std
        self.log_std_init = float(log_std_init)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        if not all(
            math.isfinite(x) for x in (
                self.log_std_init,
                self.log_std_min,
                self.log_std_max
            )
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Log standard deviation settings must be finite."
            )

        if not (
            -20.0 <= self.log_std_min 
            <= self.log_std_init
            <= self.log_std_max <= 2.0
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid log standard deviation settings."
            )

        low = torch.tensor(
            action_space.low,
            dtype=torch.float32
        )

        high = torch.tensor(
            action_space.high,
            dtype=torch.float32
        )

        if not (
            torch.isfinite(low).all()
            and torch.isfinite(high).all()
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Action bounds must be finite."
            )

        if not torch.all(high > low):
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid action bounds."
            )

        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        if state_dependent_std:
            output_dim = 2 * self.action_dim

        else:

            output_dim = self.action_dim
            self.log_std = nn.Parameter(
                torch.full(
                    (self.action_dim, ),
                    self.log_std_init
                )
            )

        self.network = MLPEncoder(
            input_shape=(input_dim,),
            hidden_dims=hidden_dims,
            output_dim=output_dim
        )

    def forward(self, features):
        output = self.network(features)

        if self.state_dependent_std:
            mean, log_std = output.chunk(
                2,
                dim=-1
            )
            log_std = log_std + self.log_std_init

        else:
            mean = output
            log_std = self.log_std.expand_as(mean)


        log_std = torch.clamp(
            log_std,
            min=self.log_std_min,
            max=self.log_std_max
        )
        std = torch.exp(log_std)

        return self.distribution_class(
            mean=mean,
            std=std
        )

    def _check_action_shape(self, action):
        if action.ndim != 2 or (
            action.shape[-1] != self.action_dim
        ):

            raise ValueError(
                f"File: {current_path}: ",
                "Invalid continuous action shape."
            )

    def to_env_action(self, action):
        self._check_action_shape(action=action)
        return torch.clamp(
            input=action,
            min=self.action_low,
            max=self.action_high
        )

    