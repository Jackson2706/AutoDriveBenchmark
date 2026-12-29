import os
from gymnasium.spaces import Box
from gymnasium.spaces import Dict as DictSpace
from src.observations.registration import register_observations
from src.core.registries import OBSERVATION_REGISTRY

current_path = os.path.relpath(__name__)

register_observations(OBSERVATION_REGISTRY)

def make_observation_adapter(
        observation_space,
        name = None
):
    if name is None:
        if isinstance(observation_space, Box):
            name = "vector"

        elif isinstance(observation_space, DictSpace):
            name = "dictionary"

        else:
            raise TypeError(
                f"File: {current_path}|Unsupported observation space: {observation_space}."
            )

    adapter = OBSERVATION_REGISTRY.build(name, observation_space)

    return adapter