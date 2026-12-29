from src.preprocessors.identity import (
    IdentityPreprocessor
)

from src.preprocessors.flatten import (
    FlattenPreprocessor
)

from src.preprocessors.image_stack import (
    ImageStackPreprocessor
)

from src.preprocessors.temporal import (
    TemporalPreprocessor
)


def register_preprocessors(registry):

    registry.register(
        "identity",
        IdentityPreprocessor
    )

    registry.register(
        "flatten",
        FlattenPreprocessor
    )

    registry.register(
        "image_stack",
        ImageStackPreprocessor
    )

    registry.register(
        "temporal",
        TemporalPreprocessor
    )