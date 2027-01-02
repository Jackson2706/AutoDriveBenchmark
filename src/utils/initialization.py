import math
import torch
import torch.nn as nn
import os

current_path = os.path.relpath(__name__)

def calculate_fans(
    weight: torch.Tensor
) -> tuple[int, int]:

    # TODO: Calculate fan-in and fan-out
    # Support linear and standard Conv2D weights

    if weight.ndim < 2:
        raise ValueError(
            f"File: {current_path}: ",
            "Weight tensor must have at least 2 dimensions."
        )
    receptive_field_size = math.prod(weight.shape[2:])
    fan_in = weight.shape[1] * receptive_field_size
    fan_out = weight.shape[0] * receptive_field_size

    return fan_in, fan_out

@torch.no_grad()
def variance_scaled_trunc_normal_(
    weight: torch.Tensor,
    scale: float = 1.0,
    fan: str = "avg"
) -> torch.Tensor:
    if scale < 0:
        raise ValueError(
            f"File: {current_path}: ",
            "Scale must be non-negative."
        )
    # Step 1: Handle scale == 0
    if scale == 0:
        return nn.init.zeros_(weight)
    # Step 2: Calculate fan-in and fan-out
    fan_in, fan_out = calculate_fans(weight=weight)
    # Step 3: Select fan denominator
    denominators = {
        "in": fan_in,
        "out": fan_out,
        "avg": (fan_in+fan_out)/2
    }

    denominator = denominators[fan]
    # Step 4: Calculate target standard deviation
    target_var = scale/denominator
    target_std = math.sqrt(target_var)
    # Step 5: Correct for truncation
    sampling_std = target_std / 0.87962566103423978
    # Step 6: Initialize weight tensor in-place
    return nn.init.trunc_normal_(
        weight,
        mean=0.0,
        std=sampling_std,
        a=-2 * sampling_std,
        b=2 * sampling_std
    )