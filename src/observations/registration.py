from src.observations.vector import VectorAdapter
from src.observations.dictionary import DictionaryAdapter

def register_observations(registry):

    registry.register(
        "vector",
        VectorAdapter
    )

    registry.register(
        "dictionary",
        DictionaryAdapter
    )