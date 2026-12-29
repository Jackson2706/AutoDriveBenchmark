def build_fixed_action(parameters):
    
    from src.algorithms.baseline.fixed_action import (
        FixedAction
    )

    return FixedAction(parameters)


def build_goal_seeking(parameters):

    from src.algorithms.baseline.goal_seeking import (
        GoalSeeking
    )

    return GoalSeeking(parameters)


def register_algorithms(registry):

    registry.register(
        "baseline/fixed_action",
        build_fixed_action
    )

    registry.register(
        "baseline/goal_seeking",
        build_goal_seeking
    )