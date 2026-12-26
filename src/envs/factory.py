import os
current_path = os.path.relpath(__file__)


def make_env(env_config):
    domain = env_config["domain"]
    simulator = env_config["simulator"]
    name = env_config["name"]
    parameter = env_config["parameters"]

    if domain == "car":
        if simulator == "metadrive":
            from metadrive import MetaDriveEnv
            env = MetaDriveEnv(parameter)

        else:
            raise ValueError(
                f"File: {current_path}|Domain: {domain}| Unsupported simulator: {simulator}"
            )

    else:
        raise ValueError(
            f"File: {current_path}|Unsupported domain: {domain}."
        )
    print(f"File: {current_path}|Created environment: {domain}/{simulator}/{name}")
    return env
