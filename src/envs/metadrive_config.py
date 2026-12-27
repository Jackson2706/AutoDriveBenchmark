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

    # Resolve custom observation
    if parameters.get("agent_observation") == "LidarRGBObservation":

        from src.envs.metadrive_observation import (
            LidarRGBObservation
        )

        parameters["agent_observation"] = LidarRGBObservation

    return parameters