from torch.distributions import Categorical
import os

from src.core.interfaces import ActionDistribution

current_path = os.path.relpath(__name__)

class CategoricalDistribution(ActionDistribution):
    def __init__(self, logits):
        if logits.ndim != 2:
            raise ValueError(
                f"File: {current_path}: ",
                "Logits must have shape (B, num_actions)."
            )

        self.distribution = Categorical(
            logits=logits
        )

    def sample(self):
        return self.distribution.sample()


    def log_prob(self, action):
        if action.shape != self.distribution.batch_shape:
            raise ValueError(
                f"File: {current_path}: ",
                "Invalid categorical action shape."
            )

        return self.distribution.log_prob(action)

    def entropy(self):
        return self.distribution.entropy()

    def deterministic_action(self):
        return self.distribution.logits.argmax(dim=-1)