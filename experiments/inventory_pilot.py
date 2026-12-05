import numpy as np

from env.perishable import PerishableInventory
from env.perishable import accounting_profit
from agents.qlearning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent


def evaluate_policy(policy, issuing="FIFO"):
    results = []

    for seed in range(1000, 1020):
        env = PerishableInventory(
            seed=seed, issuing=issuing
        )
        state = env.reset()
        records = []

        for day in range(1200):
            action = policy(state)
            next_state, reward, info = env.step(
                state, action
            )

            if day >= 200:
                records.append([
                    reward,
                    accounting_profit(info, action),
                    info["waste"],
                    info["lost"]
                ])

            state = next_state

        results.append(np.mean(records, axis=0))

    return np.mean(results, axis=0)


def show_results(name, values):
    print(name)
    print("  Daily reward:", round(values[0], 3))
    print("  Daily profit:", round(values[1], 3))
    print("  Daily waste:", round(values[2], 3))
    print("  Daily lost sales:", round(values[3], 3))


def main():
    algorithms = {
        "Q-learning": QLearningAgent,
        "SARSA": SARSAAgent,
        "Monte Carlo": MonteCarloAgent
    }

    for budget in [20000, 200000]:
        print("\nTraining budget:", budget)

        for name, Agent in algorithms.items():
            env = PerishableInventory(seed=0)
            agent = Agent(
                n_actions=env.Q + 1,
                seed=0
            )

            agent.train(
                env,
                episodes=budget // 500,
                episode_length=500
            )

            values = evaluate_policy(agent.predict)
            show_results(name, values)

    baseline = lambda state: min(
        10, max(0, 8 - sum(state))
    )

    show_results(
        "\nOrder-up-to baseline (S=8)",
        evaluate_policy(baseline)
    )


if __name__ == "__main__":
    main()
