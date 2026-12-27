from copy import deepcopy


def prepare_metadrive_parameters(parameters):

    parameters = deepcopy(parameters)

    # Resolve camera sensor
    sensors = parameters.get("sensors", {})

    for name, specification in sensors.items():

        if specification and specification[0] == "RGBCamera":

            from metadrive.component.sensors.rgb_camera import (
                RGBCamera
            )

            sensors[name] = (
                RGBCamera,
                *specification[1:]
            )

    # Resolve custom observation classes
    observation_name = parameters.get("agent_observation")

    if observation_name in [
        "CameraStateObservation",
        "LidarRGBObservation",
    ]:

        from src.envs.metadrive_observation import (
            CameraStateObservation,
            LidarRGBObservation,
        )

        observation_classes = {
            "CameraStateObservation": CameraStateObservation,
            "LidarRGBObservation": LidarRGBObservation,
        }

        parameters["agent_observation"] = (
            observation_classes[observation_name]
        )

    return parameters