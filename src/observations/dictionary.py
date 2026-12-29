import os
import numpy as np
from collections.abc import Mapping
from gymnasium.spaces import Box
from gymnasium.spaces import Dict as DictSpace

from src.core.interfaces import BaseObservationAdapter

current_path = os.path.relpath(__name__)

class DictionaryAdapter(BaseObservationAdapter):

    def __init__(self, observation_space):
        if not isinstance(observation_space, DictSpace):
            raise TypeError(
                f"File:{current_path}: DictionaryAdapter requires a Dict space."
            )

        for name, space in observation_space.spaces.items():
            if not isinstance(space, Box):
                raise TypeError(
                    f"File: {current_path}: Unsupported observation space: {name}."
                )

        self._observation_space = observation_space

    @property
    def observation_space(self):
        return self._observation_space

    def adapt(self, observation):
        if not isinstance(observation, Mapping):
            raise TypeError(
                f"File: {current_path}: Expected a dictionary observation."
            )

        adapted = {}
        for name, value in observation.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    f"File: {current_path}|Expected NumPy array for: {name}."
                )

            adapted[name] = value.copy()

        if not self.observation_space.contains(adapted):
            raise ValueError(
                f"File: {current_path}: Invalid dictionary observation."
            )

        return adapted