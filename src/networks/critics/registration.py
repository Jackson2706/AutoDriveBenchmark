from src.networks.critics.value import (
    ValueCritic
)

from src.networks.critics.q_value import (
    QCritic
)


def register_critics(registry):

    registry.register(
        "value",
        ValueCritic
    )

    registry.register(
        "q_value",
        QCritic
    )