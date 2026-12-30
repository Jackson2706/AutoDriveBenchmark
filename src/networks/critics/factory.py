from src.core.registries import CRITIC_REGISTRY

from src.networks.critics.registration import (
    register_critics
)


register_critics(CRITIC_REGISTRY)


def make_critic(
    input_dim,
    name,
    **parameters
):

    return CRITIC_REGISTRY.build(
        name,
        input_dim=input_dim,
        **parameters
    )