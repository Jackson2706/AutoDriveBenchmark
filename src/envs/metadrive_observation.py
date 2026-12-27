import gymnasium as gym

from metadrive.obs.observation_base import BaseObservation
from metadrive.obs.image_obs import ImageObservation
from metadrive.obs.state_obs import (
    StateObservation,
    LidarStateObservation,
)


class LidarRGBObservation(BaseObservation):

    vector_observation_class = LidarStateObservation

    def __init__(self, config):

        super().__init__(config)

        self.vector_obs = self.vector_observation_class(
            config
        )

        self.image_obs = ImageObservation(
            config,
            config["vehicle_config"]["image_source"],
            config["norm_pixel"],
        )

    @property
    def observation_space(self):

        return gym.spaces.Dict({
            "state": self.vector_obs.observation_space,
            "image": self.image_obs.observation_space,
        })

    def observe(self, vehicle):

        return {
            "state": self.vector_obs.observe(vehicle),
            "image": self.image_obs.observe(),
        }

    def reset(self, *args, **kwargs):

        super().reset(*args, **kwargs)

        self.vector_obs.reset(*args, **kwargs)
        self.image_obs.reset(*args, **kwargs)

        # Ensure image buffer matches observation dtype
        self.image_obs.state = self.image_obs.state.astype(
            self.image_obs.observation_space.dtype,
            copy=False,
        )

    def destroy(self):

        self.vector_obs.destroy()
        self.image_obs.destroy()

        super().destroy()


class CameraStateObservation(LidarRGBObservation):

    vector_observation_class = StateObservation