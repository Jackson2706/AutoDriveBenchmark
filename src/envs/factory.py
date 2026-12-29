import os

from src.core.registries import ENV_REGISTRY
from src.envs.registration import register_envs


current_path = os.path.relpath(__file__)

# Register available environment constructors
register_envs(ENV_REGISTRY)


def make_env(env_config):

    domain = env_config["domain"]
    simulator = env_config["simulator"]
    name = env_config["name"]

    key = f"{domain}/{simulator}"

    env = ENV_REGISTRY.build(
        key,
        env_config
    )

    print(
        f"File: {current_path}|"
        f"Created environment: {key}/{name}|"
        f"Class: {type(env).__name__}"
    )

    return env