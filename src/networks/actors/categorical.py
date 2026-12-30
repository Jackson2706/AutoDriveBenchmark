import torch
import os
from gymnasium.spaces import Discrete

from src.core.interfaces import BaseActor

from src.networks.encoders.mlp import MLPEncoder

from src.networks.distributions.categorical import (
    CategoricalDistribution
)

current_path = os.path.relpath(__name__)

class CategoricalActor(BaseActor):

    def __init__(
        self,
        input_dim,
        action_space,
        hidden_dims=(256, 256)
    ):

        super().__init__()

        if not isinstance(action_space, Discrete):

            raise TypeError(
                f"File: {current_path}: ",
                "CategoricalActor requires a Discrete space."
            )

        self.input_dim = input_dim

        self.num_actions = int(action_space.n)

        self.start = int(action_space.start)

        self.network = MLPEncoder(
            input_shape=(input_dim,),
            hidden_dims=hidden_dims,
            output_dim=self.num_actions
        )

    def forward(self, features):

        logits = self.network(features)

        return CategoricalDistribution(
            logits=logits
        )

    def to_env_action(self, action):

        if action.ndim != 1:

            raise ValueError(
                f"File: {current_path}: ",
                "Expected categorical action shape (B,)."
            )

        if action.dtype != torch.long:

            raise TypeError(
                f"File: {current_path}: ",
                "Categorical actions must be integer indices."
            )

        return action + self.start