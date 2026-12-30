import os
import torch

from src.core.interfaces import BaseQCritic
from src.networks.encoders.mlp import MLPEncoder

current_path = os.path.relpath(__name__)

class QCritic(BaseQCritic):
    def __init__(
            self,
            input_dim,
            action_dim,
            hidden_dims=(256, 256)
    ):
        super().__init__()

        if input_dim <= 0 or action_dim <= 0:
            raise ValueError(
                f"File: {current_path}: ",
                "Input and action dimensions must be positive."
            )

        self.input_dim = input_dim
        self.action_dim = action_dim
        self.network = MLPEncoder(
            input_shape=(input_dim + action_dim,),
            hidden_dims=hidden_dims,
            output_dim=1
        )

    def forward(self, features, action):
        if features.ndim != 2 or (
            features.shape[-1] != self.input_dim
        ):
            raise ValueError(
                f"File: {current_path}: ",
                 "Invalid QCritic feature shape."
            )

        if action.ndim != 2 or (
            action.shape[-1] != self.action_dim
        ):
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid QCritic action shape."
            )

        if features.shape[0] != action.shape[0]:
            raise ValueError(
                f"File: {current_path}: ",
                "Features and actions must have "
                "the same batch size."
            )

        if features.device != action.device:
            raise ValueError(
                f"File: {current_path}: ",
                "Features and actions must use "
                "the same device."
            )

        if features.dtype != action.dtype:
            raise ValueError(
                f"File: {current_path}: ",
                "Features and actions must use "
                "the same dtype."
            )

        combined = torch.cat(
            [features, action],
            dim=-1
        )

        value = self.network(combined)
        return value.squeeze(-1)