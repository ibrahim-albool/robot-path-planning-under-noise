from .robotmotion import RobotControlEngine
import numpy as np


class RobotEnv:
    def __init__(self, dynamics_randomization=False):
        self.vis = None
        self.control_engine = RobotControlEngine(self, dynamics_randomization)

    def step(self, action):
        return self.control_engine.processStep(action)

    def reset(self):
        return self.control_engine.initializer.reset()

    def render(self):

        return self.control_engine.get_full_state()
