from src.core.registry import Registry

ENV_REGISTRY          = Registry("environment")
OBSERVATION_REGISTRY  = Registry("observation")
PREPROCESSOR_REGISTRY = Registry("preprocessor")
ENCODER_REGISTRY      = Registry("encoder")
FUSION_REGISTRY       = Registry("fusion")
ACTOR_REGISTRY        = Registry("actor")
CRITIC_REGISTRY       = Registry("critic")
ALGORITHM_REGISTRY    = Registry("algorithm")
