from src.core.registries import ENCODER_REGISTRY

from src.networks.encoders.registration import (
    register_encoders
)


register_encoders(ENCODER_REGISTRY)


def make_encoder(
    input_shape,
    name,
    **parameters
):

    return ENCODER_REGISTRY.build(
        name,
        input_shape=input_shape,
        **parameters
    )