"""Tests for env/gym_wrapper.py (M3). Run: .venv/bin/python -m pytest env/test_gym_wrapper.py"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from env.gym_wrapper import PerishableGymEnv
from env.perishable import PerishableInventory, accounting_profit


# ----- API: what Gymnasium and SB3 expect -----

def test_passes_gymnasium_checker():
    gym_check_env(PerishableGymEnv(seed=0), skip_render_check=True)


def test_passes_sb3_checker():
    sb3_check_env(PerishableGymEnv(seed=0), warn=False)


@pytest.mark.parametrize("m, Q", [(3, 10), (8, 10), (4, 6)])
def test_spaces_follow_the_interface(m, Q):
    env = PerishableGymEnv(m=m, Q=Q)
    assert env.observation_space.shape == (m - 1,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.n == Q + 1


# ----- the wrapper must be the same MDP as the simulator -----

def test_observation_is_stock_over_Q():
    env = PerishableGymEnv(seed=1)
    obs, info = env.reset()
    np.testing.assert_allclose(obs, np.array(info["state"]) / 10)
    for _ in range(50):
        obs, *_ , info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        np.testing.assert_allclose(obs, np.array(env.state) / 10)


@pytest.mark.parametrize("issuing", ["FIFO", "LIFO"])
def test_matches_simulator_step_by_step(issuing):
    """Same seed and same orders: wrapper and raw simulator walk the same path."""
    start, scale = (2, 3), 50.0
    env = PerishableGymEnv(seed=7, issuing=issuing, reward_scale=scale)
    twin = PerishableInventory(seed=7, issuing=issuing)
    env.reset(seed=7, options={"state": start})   # a given start draws no random number

    state = start
    orders = np.random.default_rng(0).integers(0, 11, size=200)
    for q in orders:
        obs, r, *_ , info = env.step(q)
        state, raw, flows = twin.step(state, int(q))
        assert env.state == state
        assert r == pytest.approx(raw / scale)
        assert info["reward"] == pytest.approx(raw)
        assert {k: info[k] for k in flows} == flows


def test_info_has_profit_and_conserves_units():
    env = PerishableGymEnv(seed=3)
    env.reset()
    for _ in range(200):
        before = sum(env.state)
        q = int(env.action_space.sample())
        *_, info = env.step(q)
        assert before + q == info["sales"] + info["waste"] + info["carried"]
        assert info["profit"] == pytest.approx(accounting_profit(info, q))


# ----- episodes and seeding -----

def test_episode_is_truncated_never_terminated():
    env = PerishableGymEnv(seed=0, max_days=30)
    env.reset()
    for day in range(1, 31):
        *_, terminated, truncated, _ = env.step(5)
        assert not terminated
        assert truncated == (day == 30)


def test_same_seed_same_run_and_new_seed_new_run():
    def run(seed):
        env = PerishableGymEnv()
        obs, _ = env.reset(seed=seed)
        path = [obs]
        for _ in range(100):
            path.append(env.step(4)[0])
        return np.array(path)

    np.testing.assert_array_equal(run(11), run(11))
    assert not np.array_equal(run(11), run(12))


def test_start_state_option():
    env = PerishableGymEnv()
    obs, info = env.reset(options={"state": (0, 10)})
    assert info["state"] == (0, 10)
    np.testing.assert_allclose(obs, [0.0, 1.0])
    with pytest.raises(KeyError):
        env.reset(options={"state": (0, 11)})     # 11 > Q: not a valid shelf


# ----- misuse fails loudly -----

def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        PerishableGymEnv().step(0)


def test_inventory_and_kwargs_together_raise():
    with pytest.raises(ValueError):
        PerishableGymEnv(inventory=PerishableInventory(), m=4)


def test_wraps_an_existing_inventory():
    inv = PerishableInventory(m=4, issuing="LIFO")
    env = PerishableGymEnv(inventory=inv)
    assert env.inv is inv
    assert env.observation_space.shape == (3,)


def test_reward_offset_shifts_then_scales_and_keeps_raw_in_info():
    env = PerishableGymEnv(seed=5, reward_scale=50.0, reward_offset=17.0)
    twin = PerishableInventory(seed=5)
    env.reset(options={"state": (1, 2)})
    state = (1, 2)
    for q in [0, 3, 7, 10, 5]:
        _, r, *_, info = env.step(q)
        state, raw, _ = twin.step(state, q)
        assert r == pytest.approx((raw - 17.0) / 50.0)
        assert info["reward"] == pytest.approx(raw)
