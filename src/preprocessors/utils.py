import os
import math

current_path = os.path.relpath(__name__)

def check_input_shape(observation, input_shape):
    if tuple(observation.shape[1:]) != tuple(input_shape):
        raise ValueError(
            f"File: {current_path}: ",
            f"Expected batched input (*, {input_shape}), ",
            f"received {tuple(observation.shape)}"
        )

def validate_scale(scale):
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"File: {current_path}: ",
            "Scale must be finite and positive"
        )

    return scale

def image_dimensions(input_shape, layout):
    supported_layouts = {
        "hwc", "chw", "hwct", "tchw"
    }

    if layout not in supported_layouts:
        raise ValueError(
            f"File: {current_path}|",
            f"Unsupported image layout: {layout}"
        )

    if len(input_shape) != len(layout):
        raise ValueError(
            f"File: {current_path}|",
            "Image shape and layout do not match"
        )

    dimensions = dict(zip(layout, input_shape))
    h = dimensions["h"]
    w = dimensions["w"]
    c = dimensions["c"]
    t = dimensions.get("t", 1)

    return t, c, h, w

def to_btchw(observation, layout):
    
    if "t" in layout:

        order = [
            0,
            layout.index("t") + 1,
            layout.index("c") + 1,
            layout.index("h") + 1,
            layout.index("w") + 1
        ]

        return observation.permute(*order)

    order = [
        0,
        layout.index("c") + 1,
        layout.index("h") + 1,
        layout.index("w") + 1
    ]

    return observation.permute(*order).unsqueeze(1)