from src.core.interfaces import BaseCritic
from src.networks.encoders.mlp import MLPEncoder

class ValueCritic(BaseCritic):
    def __init__(
            self,
            input_dim,
            hidden_dims=(256, 256)
    ):
        super().__init__()
        self.input_dim = input_dim
        self.network = MLPEncoder(
            input_shape=(input_dim,),
            hidden_dims=hidden_dims,
            output_dim=1
        )

    def forward(self, features):
        value = self.network(features)
        return value.squeeze(-1)