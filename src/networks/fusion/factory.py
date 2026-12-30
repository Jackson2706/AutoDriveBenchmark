from src.core.registries import FUSION_REGISTRY

from src.networks.fusion.registration import (
    register_fusions
)


register_fusions(FUSION_REGISTRY)


def make_fusion(
    input_dims,
    name,
    **parameters
):

    return FUSION_REGISTRY.build(
        name,
        input_dims=input_dims,
        **parameters
    )