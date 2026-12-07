class TotalStockObservation:

    def __init__(self, env):
        self.env = env
        self.Q = env.Q
        self.physical_state = None

    def observe(self, state):
        return (sum(state),)

    def reset(self):
        self.physical_state = self.env.reset()
        return self.observe(self.physical_state)

    def step(self, state, action):
        assert state == self.observe(self.physical_state)

        next_state, reward, info = self.env.step(
            self.physical_state, action
        )

        self.physical_state = next_state

        return self.observe(next_state), reward, info
