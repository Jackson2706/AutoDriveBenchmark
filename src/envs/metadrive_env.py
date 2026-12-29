from src.envs.metadrive_config import (
    prepare_metadrive_parameters
)


def make_metadrive_env(env_config):

    env_type = env_config.get("env_type", "standard")

    parameters = prepare_metadrive_parameters(
        env_config["parameters"]
    )

    if env_type == "standard":

        from metadrive import MetaDriveEnv

        env = MetaDriveEnv(parameters)

    elif env_type == "safety":

        from metadrive import SafeMetaDriveEnv

        env = SafeMetaDriveEnv(parameters)

    elif env_type == "dynamics":

        from metadrive.envs.varying_dynamics_env import (
            VaryingDynamicsEnv
        )

        for key, value in parameters.get(
            "random_dynamics", {}
        ).items():

            if isinstance(value, list):

                parameters["random_dynamics"][key] = (
                    tuple(value)
                )

        env = VaryingDynamicsEnv(parameters)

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
                f"Unsupported scenario: {scenario}"
            )

        env = env_classes[scenario](parameters)

    elif env_type == "scenario":

        from metadrive.envs.scenario_env import ScenarioEnv
        from metadrive.engine.asset_loader import AssetLoader

        dataset = env_config["dataset"]

        parameters = parameters.copy()

        parameters["data_directory"] = AssetLoader.file_path(
            dataset,
            unix_style=False
        )

        env = ScenarioEnv(parameters)

    else:

        raise ValueError(
            f"Unsupported MetaDrive environment: {env_type}"
        )

    return env