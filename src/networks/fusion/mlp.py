from src.core.interfaces import BaseFusion
from src.networks.fusion.concat import ConcatFusion
from src.networks.encoders.mlp import MLPEncoder

class MLPFusion(BaseFusion):
    def __init__(
            self,
            input_dims,
            output_dim,
            hidden_dims=(256,)
    ):
        super().__init__()

        self.concat = ConcatFusion(
            input_dims=input_dims
        )

        self.mlp = MLPEncoder(
            input_shape=(self.concat.output_dim,),
            hidden_dims=hidden_dims,
            output_dim=output_dim
        )

    @property
    def output_dim(self):
        return self.mlp.output_dim

    def forward(self, features):
        concatenated = self.concat(features)
        fused = self.mlp(concatenated)

        return fused