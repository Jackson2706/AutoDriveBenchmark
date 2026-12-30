import torch
from torch.distributions import Normal, Independent
import os

from src.core.interfaces import ReparameterizedActionDistribution

current_path = os.path.relpath(__name__)

class GaussianDistribution(ReparameterizedActionDistribution):
    def __init__(self, mean, std):
        if mean.ndim != 2:
            raise ValueError(
                f"File: {current_path}: ",
                "Mean must have shape (B, action_dim)."
            )

        self.mean = mean
        self.std = torch.broadcast_to(
            std,
            mean.shape
        )

        self.distribution = Independent(
            Normal(self.mean, self.std),
            reinterpreted_batch_ndims=1
        )

    def sample(self):
        return self.distribution.sample()

    def rsample(self):
        return self.distribution.rsample()

    def log_prob(self, action):
        if action.shape != self.mean.shape:
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid continuous action shape."
            )

        return self.distribution.log_prob(action)

    def entropy(self):
        return self.distribution.entropy()

    def deterministic_action(self):
        return self.mean