from src.networks.encoders.identity import (
    IdentityEncoder
)

from src.networks.encoders.mlp import (
    MLPEncoder
)

from src.networks.encoders.cnn2d import (
    CNN2DEncoder
)


def register_encoders(registry):

    registry.register(
        "identity",
        IdentityEncoder
    )

    registry.register(
        "mlp",
        MLPEncoder
    )

    registry.register(
        "cnn2d",
        CNN2DEncoder
    )