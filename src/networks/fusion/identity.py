import os 

from src.core.interfaces import BaseFusion
from src.networks.fusion.utils import validate_features, validate_input_dims

current_path = os.path.relpath(__name__)

class IdentityFusion(BaseFusion):
    def __init__(self, input_dims):
        super().__init__()
        self.input_dims = validate_input_dims(
            input_dims=input_dims
        )
        if len(self.input_dims) != 1:
            raise ValueError(
                f"File: {current_path}: ",
                "IdentityFusion requires exactly one modality."               
            )

        self.name = next(iter(self.input_dims))

    @property
    def output_dim(self):
        return self.input_dims[self.name]

    def forward(self, features):
        validate_features(
            features=features,
            input_dims=self.input_dims
        )

        return features[self.name]