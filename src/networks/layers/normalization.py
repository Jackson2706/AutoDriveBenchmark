import torch
from torch import nn


class ChannelLayerNorm2d(nn.Module):
    def __init__(
        self,
        channels: int,
        eps: float = 1e-3
    ):
        super().__init__()

        self.norm = nn.LayerNorm(
            channels,
            eps=eps
        )

    def forward(self, x: torch.Tensor):

        # Step 1: NCHW -> NHWC
        x = x.transpose(dim0=1, dim1=-1)
        # Step 2: Apply self.norm
        x = self.norm(x)
        # Step 3: NHWC -> NCHW
        x = x.transpose(dim0=-1, dim1=1)
        # Step 4: Return x
        return x