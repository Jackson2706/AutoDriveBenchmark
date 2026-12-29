import os

current_path = os.path.realpath(__name__)

class Registry:
    def __init__(self, name):
        self.name = name
        self._components = {}

    def register(self, name, component):
        if name in self._components:
            raise ValueError(
                f"File: {current_path}|{self.name}: {name} is ready registered."
            )

        if not callable(component):  # callable(): built-in function is to check if it is a function.
            raise TypeError(
                f"File: {current_path}|{self.name}: {name} must be callable."
            )

        self._components[name] = component

    def get(self, name):

        if name not in self._components:
            raise KeyError(
                f"File: {current_path}|{self.name}: {name} is not registered.",
                f"File: {current_path}|Available: {self.list()}"
            )

        return self._components[name]

    def build(self, name, *args, **kwargs):
        component = self.get(name)
        return component(*args, **kwargs)

    def list(self):
        return sorted(self._components.keys())