from typing import Protocol, Any
from gymnasium.spaces import Space
import numpy as np
from gymnasium.spaces import Dict as DictSpace
import torch
from torch import nn
from abc import ABC, abstractmethod
from typing import Mapping

class Environment(Protocol):
    observation_space: Space
    action_space: Space

    def reset(
            self,
            *,
            seed: int | None = None,
            options: dict | None = None
    ) -> tuple[Any, dict]:
        ...

    def step(
            self,
            action: Any
    ) -> tuple[Any, float, bool, bool, dict]: 
        #[next_state, reward, terminated, truncated, infor]
        ...

    def close(self) -> None:
        ...


class BaseEncoder(nn.Module, ABC):
    @property
    @abstractmethod
    def output_dim(self) -> int:
        ...

    @abstractmethod
    def forward(
        self,
        observation: torch.Tensor
    ) -> torch.Tensor:
        ...


class BaseObservationAdapter(ABC):
    @property
    @abstractmethod
    def observation_space(self) -> DictSpace:
        ...

    @abstractmethod
    def adapt(
        self,
        observation: Any
    ) -> dict[str, np.ndarray]:
        ...

class BasePreprocessor(nn.Module, ABC):
    @property
    @abstractmethod
    def output_shape(self) -> tuple[int, ...]:
        ...

    @abstractmethod
    def forward(
        self, 
        observation: torch.Tensor
    ) -> torch.Tensor:
        ...


class BaseFusion(nn.Module, ABC):
    @property
    @abstractmethod
    def output_dim(self) -> int:
        ...

    @abstractmethod
    def forward(
        self,
        features: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        ...

class ActionDistribution(Protocol):
    def sample(self) -> torch.Tensor:
        ...

    def log_prob(
            self,
            action: torch.Tensor
    ) -> torch.Tensor:
        ...

    def entropy(self) -> torch.Tensor:
        ...

    def deterministic_action(self) -> torch.Tensor:
        ...

class ReparameterizedActionDistribution(
    ActionDistribution,
    Protocol
):

    def rsample(self) -> torch.Tensor:
        ...


class BaseActor(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        features: torch.Tensor
    ) -> ActionDistribution:
        ...

    @abstractmethod
    def to_env_action(
        self,
        action: torch.Tensor
    ) -> torch.Tensor:
        ...

class BaseCritic(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        features: torch.Tensor
    ) -> torch.Tensor:
        ...

class BaseQCritic(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        features: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        ...