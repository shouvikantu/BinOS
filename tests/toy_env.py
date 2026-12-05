import numpy as np


class ToyEnvironment:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n_actions = 2

    def states(self):
        return [(0,), (1,), (2,)]

    def reset(self):
        return (int(self.rng.integers(0, 3)),)

    def step(self, state, action):
        s = state[0]

        if action == 0:
            next_state = state
            reward = -1.0

        elif action == 1:
            next_state = ((s + 1) % 3,)
            reward = 10.0 if s == 1 else 0.0

        else:
            raise ValueError("Invalid action")

        return next_state, reward, {}
