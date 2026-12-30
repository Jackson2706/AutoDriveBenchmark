from src.networks.actors.gaussian import (
    GaussianActor
)

from src.networks.actors.tanh_gaussian import (
    TanhGaussianActor
)

from src.networks.actors.categorical import (
    CategoricalActor
)


def register_actors(registry):

    registry.register(
        "gaussian",
        GaussianActor
    )

    registry.register(
        "tanh_gaussian",
        TanhGaussianActor
    )

    registry.register(
        "categorical",
        CategoricalActor
    )