def build_metadrive(env_config):
    
    from src.envs.metadrive_env import make_metadrive_env

    return make_metadrive_env(env_config)


def build_safety_gymnasium(env_config):

    from src.envs.safety_gymnasium_env import (
        make_safety_gymnasium_env
    )

    return make_safety_gymnasium_env(env_config)


def build_x500(env_config):

    from src.envs.uav.x500_env import X500Env

    return X500Env(env_config)


def register_envs(registry):

    registry.register(
        "car/metadrive",
        build_metadrive
    )

    registry.register(
        "robotics/safety_gymnasium",
        build_safety_gymnasium
    )

    registry.register(
        "uav/gazebo_px4",
        build_x500
    )