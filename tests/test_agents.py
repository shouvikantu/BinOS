import numpy as np
import pytest

from tests.toy_env import ToyEnvironment
from agents.tabular_base import TabularAgent
from agents.qlearning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent


def test_environment():
    env = ToyEnvironment()

    for s in range(3):
        assert env.step((s,), 0) == ((s,), -1.0, {})

        expected_reward = 10.0 if s == 1 else 0.0
        assert env.step((s,), 1) == (
            ((s + 1) % 3,), expected_reward, {}
        )


def test_q_initialization():
    agent = TabularAgent(n_actions=2)
    assert np.allclose(agent.get_q((0,)), [0, 0])


def test_epsilon_decay():
    agent = TabularAgent(n_actions=2)
    agent.update_epsilon(50, 100)
    assert agent.epsilon == pytest.approx(0.525)

    agent.update_epsilon(150, 100)
    assert agent.epsilon == pytest.approx(0.05)


def test_adaptive_learning_rate():
    agent = TabularAgent(
        n_actions=2, adaptive_alpha=True
    )

    assert agent.get_learning_rate((0,), 1) == 1.0
    assert agent.get_learning_rate((0,), 1) == (
        pytest.approx(1 / 2**0.6)
    )


def test_qlearning_update():
    agent = QLearningAgent(n_actions=2)
    agent.get_q((2,))[:] = [5, 20]

    agent.update((1,), 1, 10.0, (2,))

    assert agent.Q[(1,)][1] == pytest.approx(2.98)


def test_sarsa_update():
    agent = SARSAAgent(n_actions=2)
    agent.get_q((2,))[:] = [5, 20]

    agent.update((1,), 1, 10.0, (2,), 0)

    assert agent.Q[(1,)][1] == pytest.approx(1.495)


def test_monte_carlo_returns():
    agent = MonteCarloAgent(n_actions=2)

    trajectory = [
        ((0,), 1, 0),
        ((1,), 1, 10),
        ((2,), 1, 0)
    ]

    returns = agent.update_episode(trajectory)

    assert np.allclose(returns, [9.9, 10, 0])
    assert agent.Q[(0,)][1] == pytest.approx(0.99)
    assert agent.Q[(1,)][1] == pytest.approx(1.0)


def test_monte_carlo_truncation():
    agent = MonteCarloAgent(n_actions=2)

    trajectory = [
        ((0,), 1, 0),
        ((1,), 1, 10),
        ((2,), 1, 0)
    ]

    agent.update_episode(trajectory, update_length=1)

    assert agent.Q[(0,)][1] == pytest.approx(0.99)
    assert (1,) not in agent.Q
    assert (2,) not in agent.Q


@pytest.mark.parametrize(
    "agent_class, episodes, episode_length",
    [
        (QLearningAgent, 200, 100),
        (SARSAAgent, 200, 100),
        (MonteCarloAgent, 40, 500)
    ]
)
def test_learned_policy(
    agent_class, episodes, episode_length
):
    env = ToyEnvironment(seed=0)
    agent = agent_class(n_actions=2, seed=0)

    agent.train(
        env,
        episodes=episodes,
        episode_length=episode_length
    )

    policy = [agent.predict(s) for s in env.states()]

    assert policy == [1, 1, 1]


@pytest.mark.parametrize(
    "agent_class, expected_updates",
    [
        (QLearningAgent, 1000),
        (SARSAAgent, 1000),
        (MonteCarloAgent, 600),
    ]
)
def test_visitation_counts(agent_class, expected_updates):
    env = ToyEnvironment(seed=0)
    agent = agent_class(n_actions=2, seed=0)

    agent.train(env, episodes=2, episode_length=500)

    assert agent.total_interactions == 1000
    assert sum(agent.state_visits.values()) == 1000
    assert sum(agent.action_visits.values()) == 1000
    assert sum(agent.visits.values()) == expected_updates
