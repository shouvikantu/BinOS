"""Gymnasium wrapper around the perishable-inventory simulator (M3, docs/INTERFACE.md section 3).

Deep RL libraries such as Stable-Baselines3 expect the Gymnasium API: an env that holds its
own state and answers reset() and step(action). Our simulator is stateless on purpose
(step(state, q) -> next_state), so this wrapper only adds the bookkeeping:

- it remembers the current shelf,
- turns the shelf into a network-friendly observation x / Q in [0, 1]^(m-1),
- scales the reward: (reward - reward_offset) / reward_scale (defaults 0 and 50),
- cuts the never-ending task into episodes of `max_days` days.

All demand randomness still comes from the simulator's own generator, so the wrapper adds no
randomness of its own.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.perishable import PerishableInventory, accounting_profit


class PerishableGymEnv(gym.Env):
    """One step = one day. Action = units ordered (0..Q). Observation = stock by age / Q."""

    metadata = {"render_modes": []}

    def __init__(self, inventory=None, reward_scale=50.0, max_days=500, reward_offset=0.0, **env_kwargs):
        """
        inventory     an existing PerishableInventory; if None, one is built from env_kwargs
                      (m, Q, lam, issuing, seed, ... with the defaults from docs/INTERFACE.md).
        reward_scale  the reward is divided by this. A day earns about 17 at the optimum, and with
                      gamma = 0.99 values reach about 17 * 100 = 1700; dividing by 50 keeps the
                      network's targets around 30 instead.
        reward_offset subtracted from every reward before scaling (M6). Shifting all rewards by a
                      constant c shifts every Q(s, a) by c / (1 - gamma), the same for every order,
                      so the best policy does not change. With c near the average daily reward the
                      values start near 0, so the network does not first have to learn a level of
                      about 1700 (the cause of DQN's slow, drifting values in E6a).
        max_days      episode length. The task never ends, so episodes are *truncated*, not
                      terminated: SB3 then still bootstraps from the next state at the cut.
        """
        super().__init__()
        if inventory is not None and env_kwargs:
            raise ValueError("pass either an inventory or env_kwargs, not both")
        self.inv = inventory if inventory is not None else PerishableInventory(**env_kwargs)
        self.reward_scale = float(reward_scale)
        self.reward_offset = float(reward_offset)
        self.max_days = int(max_days)

        m, Q = self.inv.m, self.inv.Q
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(m - 1,), dtype=np.float32)
        self.action_space = spaces.Discrete(Q + 1)

        self.state = None   # current shelf, a tuple (x_1, ..., x_{m-1})
        self.day = 0        # days played in the current episode

    def observe(self, state):
        """Shelf tuple -> observation vector. Public so experiments can score every state (M4)."""
        return np.asarray(state, dtype=np.float32) / self.inv.Q

    def reset(self, *, seed=None, options=None):
        """Start a new episode.

        seed      reseeds the simulator's generator (demand and start state), so a seeded run
                  repeats exactly.
        options   {"state": (x_1, ..., x_{m-1})} starts from a given shelf; otherwise the start
                  shelf is drawn uniformly from all states, like env.reset() in Act 1.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.inv.rng = np.random.default_rng(seed)

        if options and "state" in options:
            start = tuple(int(x) for x in options["state"])
            self.inv.state_index(start)          # raises KeyError if the shelf is not a valid state
            self.state = start
        else:
            self.state = self.inv.reset()
        self.day = 0
        return self.observe(self.state), {"state": self.state}

    def step(self, action):
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        q = int(action)
        next_state, reward, flows = self.inv.step(self.state, q)

        # Keep the unscaled numbers in info so evaluation never has to undo the scaling.
        info = dict(flows, state=self.state, order=q, reward=reward,
                    profit=accounting_profit(flows, q, self.inv.p, self.inv.c, self.inv.h))

        self.state = next_state
        self.day += 1
        terminated = False                        # no terminal state: the shop never closes
        truncated = self.day >= self.max_days     # episode cut for training/logging only
        return self.observe(next_state), (reward - self.reward_offset) / self.reward_scale, terminated, truncated, info
