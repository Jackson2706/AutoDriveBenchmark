import os
current_path = os.path.relpath(__file__)


def make_env(env_config):
    domain = env_config["domain"]
    simulator = env_config["simulator"]
    name = env_config["name"]
    parameter = env_config["parameters"]
    env_type = env_config.get("env_type", "standard")

    if domain == "car":
        if simulator == "metadrive":
            from src.envs.metadrive_config import (
                prepare_metadrive_parameters
            )
            parameter = prepare_metadrive_parameters(
                env_config["parameters"]
            )
            if env_type == "standard":
                from metadrive import MetaDriveEnv
                env = MetaDriveEnv(parameter)

            elif env_type == "safety":
                from metadrive import SafeMetaDriveEnv
                env = SafeMetaDriveEnv(parameter)

            elif env_type == "dynamics":
                from metadrive.envs.varying_dynamics_env import VaryingDynamicsEnv
                # Convert YAML lists to Python tuples
                for key, value in parameter.get("random_dynamics", {}).items():
                    if isinstance(value, list):
                        parameter["random_dynamics"][key] = tuple(value)
                env = VaryingDynamicsEnv(parameter)

            elif env_type == "multi_agent":
                from metadrive import (
                    MultiAgentMetaDrive,
                    MultiAgentRoundaboutEnv,
                    MultiAgentIntersectionEnv,
                    MultiAgentTollgateEnv,
                    MultiAgentBottleneckEnv,
                    MultiAgentParkingLotEnv
                )

                env_classes = {
                    "pgma": MultiAgentMetaDrive,
                    "roundabout": MultiAgentRoundaboutEnv,
                    "intersection": MultiAgentIntersectionEnv,
                    "tollgate": MultiAgentTollgateEnv,
                    "bottleneck": MultiAgentBottleneckEnv,
                    "parkinglot": MultiAgentParkingLotEnv
                }

                scenario = env_config["scenario"]

                if scenario not in env_classes:
                    raise ValueError(
                        f"File: {current_path}|Domain: {domain}|Simulator: {simulator}|Env Type: {env_type}| Unspoorted scenario: {scenario}."
                    )

                env = env_classes[scenario](parameter)

            elif env_type == 'scenario':
                from metadrive.envs.scenario_env import ScenarioEnv
                from metadrive.engine.asset_loader import AssetLoader

                dataset = env_config["dataset"]
                parameter = parameter.copy()
                parameter["data_directory"] = AssetLoader.file_path(
                    dataset,
                    unix_style=False
                )
                env = ScenarioEnv(parameter)
            else:
                raise ValueError(
                    f"File: {current_path}|Domain: {domain}|Simulator: {simulator}| Unsupported Env Type: {env_type}."
                )

        else:
            raise ValueError(
                f"File: {current_path}|Domain: {domain}| Unsupported simulator: {simulator}"
            )

    elif domain == "robotics":
        if simulator == "safety_gymnasium":
            from src.envs.safety_gymnasium_env import (
                make_safety_gymnasium_env
            )
            env = make_safety_gymnasium_env(
                env_config=env_config
            )

    elif domain == "uav":
        if simulator == "gazebo_px4":
            from src.envs.uav.x500_env import X500Env
            env = X500Env(env_config)
        else:
            raise ValueError(
                f"File: {current_path}|Domain: {domain}| Unsupported simulator: {simulator}"
            )

    else:
        raise ValueError(
            f"File: {current_path}|Unsupported domain: {domain}."
        )
    print(
            f"File: {__file__}|"
            f"Created environment: {domain}/{simulator}/{name}|"
            f"Class: {type(env).__name__}"
        )    
    return env
