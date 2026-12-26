
import os
import numpy as np

current_path = os.path.relpath(__file__)


class FixedAction:

    def __init__(self, parameter):

        self.action = np.array(
            parameter["action"],
            dtype=np.float32
        )

        print(
            f"File: {current_path}|"
            f"Initialized FixedAction|"
            f"Action: {self.action}"
        )

    def predict(self, observation):

        return self.action.copy()
