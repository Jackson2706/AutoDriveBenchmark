# Install
## For Car
### AutoDrive
On macbook: pip install metadrive-simulator \
On server (CUDA): pip install "metadrive-simulator[cuda]"

## For UAV
### gym-pybullet-drones
mkdir dependencies && cd dependencies \
git clone https://github.com/learnsyslab/gym-pybullet-drones.git \
cd gym-pybullet-drones \
CFLAGS="-Dfdopen=fdopen" pip install pybullet --no-cache-dir \
pip install -e .
