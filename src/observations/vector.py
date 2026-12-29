import os 
import numpy as np

from src.core.interfaces import BaseObservationAdapter
from gymnasium.spaces import Box
from gymnasium.spaces import Dict as DictSpace

current_path = os.path.relpath(__name__)

class VectorAdapter(BaseObservationAdapter):
    def __init__(self, observation_space):
        if not isinstance(observation_space, Box):
            raise TypeError(
                f"File: {current_path}: VectorAdapter requires a Box space."
            )
        if len(observation_space.shape) != 1:
            raise ValueError(
                f"File: {current_path}: VectorAdapter requires a 1D observation."
            )

        self._observation_space = DictSpace(
            {
                "vector": observation_space
            }
        )

    @property
    def observation_space(self):
        return self._observation_space

    def adapt(self, observation):
        if not isinstance(observation, np.ndarray):
            raise TypeError(
                f"File: {current_path}: Expected a NumPy array."
            )

        adapted = {
            "vector": observation.copy()
        }

        if not self.observation_space.contains(adapted):
            raise ValueError(
                f"File: {current_path}: Invalid vector observation."
            )

        return adapted