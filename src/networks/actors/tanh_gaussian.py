import torch

from src.networks.actors.gaussian import (
    GaussianActor
)

from src.networks.distributions.tanh_gaussian import (
    TanhGaussianDistribution
)


class TanhGaussianActor(GaussianActor):

    distribution_class = TanhGaussianDistribution

    def to_env_action(self, action):

        self._check_action_shape(action)

        normalized_action = (
            self.distribution_class.squash(action)
        )

        action_scale = (
            self.action_high * 0.5
            - self.action_low * 0.5
        )

        action_bias = (
            self.action_high * 0.5
            + self.action_low * 0.5
        )

        env_action = (
            normalized_action * action_scale
            + action_bias
        )

        return torch.clamp(
            env_action,
            min=self.action_low,
            max=self.action_high
        )