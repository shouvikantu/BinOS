from agents.tabular_base import TabularAgent


class SARSAAgent(TabularAgent):

    def update(
        self, state, action, reward,
        next_state, next_action
    ):
        current_q = self.get_q(state)[action]
        next_q = self.get_q(next_state)[next_action]

        target = reward + self.gamma * next_q
        td_error = target - current_q

        alpha = self.get_learning_rate(state, action)

        self.Q[state][action] += alpha * td_error

        return td_error

    def train(self, env, episodes=1000, episode_length=200):
        rewards = []
        self.checkpoints = [self.snapshot()]
        total_steps = episodes * episode_length
        decay_steps = total_steps // 2

        step = 0

        for episode in range(episodes):
            state = env.reset()
            self.update_epsilon(step, decay_steps)

            action = self.choose_action(state)
            episode_reward = 0.0

            for _ in range(episode_length):

                next_state, reward, info = env.step(
                    state, action
                )
                self.record_visit(state, action)

                self.update_epsilon(step + 1, decay_steps)
                next_action = self.choose_action(next_state)

                self.update(
                    state, action, reward,
                    next_state, next_action
                )

                state = next_state
                action = next_action

                episode_reward += reward
                step += 1

            rewards.append(episode_reward)

            if self.total_interactions % 5000 == 0 or episode == episodes - 1:
                self.checkpoints.append(self.snapshot())

        return rewards



