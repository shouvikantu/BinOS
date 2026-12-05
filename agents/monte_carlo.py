import numpy as np
from agents.tabular_base import TabularAgent


class MonteCarloAgent(TabularAgent):

    def update_episode(self, trajectory, update_length=300):
        returns = np.zeros(len(trajectory))
        G = 0.0

        # Calculate discounted returns backwards
        for t in reversed(range(len(trajectory))):
            state, action, reward = trajectory[t]
            G = reward + self.gamma * G
            returns[t] = G

        # Every-visit Monte Carlo updates
        for t in range(min(update_length, len(trajectory))):
            state, action, reward = trajectory[t]

            current_q = self.get_q(state)[action]
            alpha = self.get_learning_rate(state, action)

            self.Q[state][action] += (
                alpha * (returns[t] - current_q)
            )

        return returns

    def train(
        self,
        env,
        episodes=1000,
        episode_length=500,
        update_length=300,
        exploring_starts=True,
    ):
        rewards = []
        self.checkpoints = [self.snapshot()]
        total_steps = episodes * episode_length
        decay_steps = total_steps // 2

        step = 0

        for episode in range(episodes):
            state = env.reset()
            trajectory = []
            episode_reward = 0.0

            for t in range(episode_length):
                self.update_epsilon(step, decay_steps)

                if t == 0 and exploring_starts:
                    action = int(
                        self.rng.integers(self.n_actions)
                    )
                else:
                    action = self.choose_action(state)

                next_state, reward, info = env.step(
                    state, action
                )
                self.record_visit(state, action)

                trajectory.append(
                    (state, action, reward)
                )

                state = next_state
                episode_reward += reward
                step += 1

            self.update_episode(
                trajectory, update_length
            )

            rewards.append(episode_reward)

            if self.total_interactions % 5000 == 0 or episode == episodes - 1:
                self.checkpoints.append(self.snapshot())

        return rewards



