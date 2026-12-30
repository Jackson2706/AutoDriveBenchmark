import math

import torch
import torch.nn.functional as F

from src.networks.distributions.gaussian import (
    GaussianDistribution
)


class TanhGaussianDistribution(
    GaussianDistribution
):

    @staticmethod
    def squash(raw_action):

        return torch.tanh(raw_action)

    def log_prob(self, action):

        # action is the PRE-TANH Gaussian sample.
        raw_action = action

        gaussian_logprob = super().log_prob(
            raw_action
        )

        log_det_jacobian = 2.0 * (
            math.log(2.0)
            - raw_action
            - F.softplus(-2.0 * raw_action)
        )

        correction = log_det_jacobian.sum(
            dim=-1
        )

        return gaussian_logprob - correction

    def entropy(self):

        # Monte Carlo estimate of squashed entropy.
        raw_action = self.rsample()

        return -self.log_prob(raw_action)