from src.networks.fusion.identity import (
    IdentityFusion
)

from src.networks.fusion.concat import (
    ConcatFusion
)

from src.networks.fusion.mlp import (
    MLPFusion
)


def register_fusions(registry):

    registry.register(
        "identity",
        IdentityFusion
    )

    registry.register(
        "concat",
        ConcatFusion
    )

    registry.register(
        "mlp",
        MLPFusion
    )