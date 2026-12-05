import numpy as np


class TabularAgent:
    def __init__(
        self,
        n_actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        adaptive_alpha=False,
        seed=0,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_start = epsilon
        self.epsilon_min = epsilon_min
        self.adaptive_alpha = adaptive_alpha

        self.rng = np.random.default_rng(seed)

        self.Q = {}
        self.visits = {}
        self.state_visits = {}
        self.action_visits = {}
        self.total_interactions = 0

    def get_q(self, state):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions)

        return self.Q[state]

    def greedy_action(self, state):
        values = self.get_q(state)
        best_actions = np.flatnonzero(
            values == np.max(values)
        )

        return int(self.rng.choice(best_actions))

    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))

        return self.greedy_action(state)

    def update_epsilon(self, step, decay_steps):
        progress = min(step / max(decay_steps, 1), 1.0)

        self.epsilon = (
            self.epsilon_start
            + progress
            * (self.epsilon_min - self.epsilon_start)
        )

    def get_learning_rate(self, state, action):
        key = (state, action)
        self.visits[key] = self.visits.get(key, 0) + 1

        if self.adaptive_alpha:
            return 1.0 / self.visits[key] ** 0.6

        return self.alpha

    def predict(self, state):
        values = self.Q.get(state)

        if values is None:
            return 0

        return int(np.argmax(values))


    def record_visit(self, state, action):
        self.total_interactions += 1

        self.state_visits[state] = (
            self.state_visits.get(state, 0) + 1
        )

        key = (state, action)

        self.action_visits[key] = (
            self.action_visits.get(key, 0) + 1
        )


    def snapshot(self):
        return {
            "interactions": self.total_interactions,
            "epsilon": self.epsilon,
            "Q": {
                state: values.copy()
                for state, values in self.Q.items()
            },
        }
