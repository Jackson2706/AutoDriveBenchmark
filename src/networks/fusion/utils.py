import os

current_path = os.path.relpath(__name__)


def validate_input_dims(input_dims):
    input_dims = dict(input_dims)

    if not input_dims:
        raise ValueError(
            f"File: {current_path}: ",
            "At least one input modality is required."
        )

    for name, dim in input_dims.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"File: {current_path}: Invalid modality name."
            )

        if type(dim) is not int or dim <= 0:
            raise ValueError(
                f"File: {current_path}|",
                f"Invalid feature dimension for: {name}"
            )

    return input_dims

def validate_features(features, input_dims):
    if set(features.keys()) != set(input_dims.keys()):
        raise ValueError(
            f"File: {current_path}|",
            f"Expected modalities: {list(input_dims)}, "
            f"received: {list(features)}"
        )

    batch_size = None
    device = None
    dtype = None

    for name, dim in input_dims.items():
        feature = features[name]
        if feature.ndim != 2 or feature.shape[1] != dim:
            raise ValueError(
                f"File: {current_path}|",
                f"{name}: expected shape (B, {dim}), "
                f"received {tuple(feature.shape)}"
            )

        if batch_size is None:
            batch_size = feature.shape[0]
            device = feature.device
            dtype = feature.dtype

        elif feature.shape[0] != batch_size:
            raise ValueError(
                f"File: {current_path}: ",
                "All modalities must have the same batch size."
            )

        elif feature.device != device:
            raise ValueError(
                f"File: {current_path}: ",
                "All modalities must use the same device."
            )

        elif feature.dtype != dtype:
            raise ValueError(
                f"File: {current_path}: ",
                "All modalities must use the same dtype."
            )