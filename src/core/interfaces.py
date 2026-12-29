from typing import Protocol, Any
from gymnasium.spaces import Space
import torch
from torch import nn
from abc import ABC, abstractmethod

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