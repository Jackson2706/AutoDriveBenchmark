from src.core.registries import ACTOR_REGISTRY

from src.networks.actors.registration import (
    register_actors
)


register_actors(ACTOR_REGISTRY)


def make_actor(
    input_dim,
    action_space,
    name,
    **parameters
):

    return ACTOR_REGISTRY.build(
        name,
        input_dim=input_dim,
        action_space=action_space,
        **parameters
    )