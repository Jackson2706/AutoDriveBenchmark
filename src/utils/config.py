from pathlib import Path
import yaml

def load_config(config_path):
    path = Path(config_path)

    with path.open(mode="r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")

    return config