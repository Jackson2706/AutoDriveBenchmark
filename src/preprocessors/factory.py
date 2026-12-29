from gymnasium.spaces import Box

from src.core.registries import (
    PREPROCESSOR_REGISTRY
)

from src.preprocessors.registration import (
    register_preprocessors
)


register_preprocessors(PREPROCESSOR_REGISTRY)


def make_preprocessor(
    observation_space,
    name,
    **parameters
):

    if not isinstance(observation_space, Box):

        raise TypeError(
            "Preprocessor requires a Box space"
        )

    return PREPROCESSOR_REGISTRY.build(
        name,
        input_shape=observation_space.shape,
        **parameters
    )