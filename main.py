
from metadrive import MetaDriveEnv


env = MetaDriveEnv({
    "use_render": False,
    "map": "S",
    "traffic_density": 0.0,
})

try:
    obs, info = env.reset(seed=0)

    for step in range(100):

        obs, reward, terminated, truncated, info = (
            env.step([0.0, 0.5])
        )

        vehicle = env.agent
        print(obs)
        # print(vehicle, dir(vehicle))
        break
        # print(
        #     "Step:", step,
        #     "Position:", vehicle.position,
        #     "Speed:", vehicle.speed,
        #     "Heading:", vehicle.heading_theta,
        # )

        if terminated or truncated:
            break

finally:
    env.close()
