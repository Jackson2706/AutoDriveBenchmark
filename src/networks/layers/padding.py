import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def calculate_same_padding(
    input_size: int,
    kernel_size: int,
    stride: int
) -> tuple[int, int]:
    if input_size <= 0 or kernel_size <= 0 or stride <= 0:
        raise ValueError(
            "Input size, kernel size and stride "
            "must be positive."
        )

    # Step 1: Calculate desired output size
    desired_out_size = math.ceil(input_size/stride)
    # Step 2: Calculate total padding
    total_padding = max((desired_out_size-1)*stride+kernel_size-input_size, 0)
    # Step 3: Calculate before and after
    before_pad = total_padding//2
    after_padding = total_padding - before_pad
    # Step 4: Return both values
    return before_pad, after_padding

class SamePad2d(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        stride: int
    ):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: torch.Tensor):

        # Step 1: Get input height and width
        h, w = x.shape[-2:]
        # Step 2: Calculate height padding
        top, bottom = calculate_same_padding(
            input_size=h,
            kernel_size=self.kernel_size,
            stride=self.stride
        )
        # Step 3: Calculate width padding
        left, right = calculate_same_padding(
            input_size=w,
            kernel_size=self.kernel_size,
            stride=self.stride
        )
        # Step 4: Apply F.pad()
        output = F.pad(
            input=x,
            pad=(left, right, top, bottom)
        )
        return output