import os
import gymnasium as gym
import safety_gymnasium2

from gymnasium.wrappers import FilterObservation

current_path = os.path.relpath(__file__)


def make_safety_gymnasium_env(env_config):

    parameters = env_config["parameters"]
    track = env_config["observation_track"]

    if track not in ["vector", "camera", "multimodal"]:
        raise ValueError(f"Unsupported input: {track}")

    # Convert native ID to Gymnasium-compatible ID
    env_id = parameters["env_id"]
    task_name, version = env_id.rsplit("-", 1)

    gym_id = (
        f"SafetyGymnasium2/"
        f"{task_name}Gymnasium-{version}"
    )

    # Configure rendering
    use_render = parameters.get("use_render", False)

    if track in ["camera", "multimodal"]:
        use_render = False

    # Initialize environment
    env = gym.make(
        gym_id,
        config=parameters.get("config", {}),
        max_episode_steps=parameters["max_episode_steps"],
        render_mode="human" if use_render else None,
    )

    try:

        # Separate camera from multimodal observations
        if track == "camera":

            if not isinstance(
                env.observation_space, gym.spaces.Dict
            ):
                raise ValueError(
                    "Camera requires dictionary observations"
                )

            keys = [
                key
                for key in env.observation_space.spaces
                if not key.endswith(("_lidar", "_compass"))
            ]

            if "vision" not in keys:
                raise ValueError("Missing vision observation")

            env = FilterObservation(
                env,
                filter_keys=keys,
            )

        print(
            f"File: {current_path}|"
            f"Environment: {env_id}|"
            f"Input: {track}|"
            f"Render: {use_render}"
        )

        return env

    except Exception:
        env.close()
        raise