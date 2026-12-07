"""M1: DQN smoke test on CartPole-v1.

Purpose: check that the SB3 + torch install can train a DQN that clearly beats
a random policy, before we point it at our own env (M3/M4).
Runs all 5 learning seeds: DQN results vary a lot by seed, so one seed is not
enough to judge (see PROJECT_LOG 2026-12-05, M1).

Run from the repo root:
    .venv/bin/python experiments/m1_cartpole_smoke.py
"""

import json
import subprocess
import time
from datetime import date
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

SEEDS = [0, 1, 2, 3, 4]                  # learning seeds (INTERFACE: 0..4)
EVAL_SEEDS = list(range(1000, 1020))     # evaluation seeds (INTERFACE: 1000..1019)
TOTAL_STEPS = 50_000
PASS_RETURN = 195.0                      # classic CartPole "solved" bar (max is 500 in v1)
PASS_SEEDS = 3                           # smoke test passes if >= 3 of 5 seeds clear the bar

# Hyperparameters from the RL Baselines3 Zoo tuned config for CartPole-v1.
DQN_KWARGS = dict(
    learning_rate=2.3e-3,
    batch_size=64,
    buffer_size=100_000,
    learning_starts=1_000,
    gamma=0.99,
    target_update_interval=10,
    train_freq=256,
    gradient_steps=128,
    exploration_fraction=0.16,
    exploration_final_eps=0.04,
    policy_kwargs=dict(net_arch=[256, 256]),
)


def run_episodes(env, act, seeds):
    """Return one undiscounted episode return per seed, acting with act(obs)."""
    returns = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done, total = False, 0.0
        while not done:
            obs, r, terminated, truncated, _ = env.step(act(obs))
            total += r
            done = terminated or truncated
        returns.append(total)
    return np.array(returns)


def main():
    eval_env = gym.make("CartPole-v1")
    rng = np.random.default_rng(0)
    random_returns = run_episodes(eval_env, lambda o: int(rng.integers(2)), EVAL_SEEDS)

    dqn_returns, train_seconds = [], []
    for seed in SEEDS:
        model = DQN("MlpPolicy", gym.make("CartPole-v1"), seed=seed, device="cpu",
                    verbose=0, **DQN_KWARGS)
        t0 = time.time()
        model.learn(total_timesteps=TOTAL_STEPS)
        train_seconds.append(time.time() - t0)
        r = run_episodes(eval_env, lambda o: int(model.predict(o, deterministic=True)[0]),
                         EVAL_SEEDS)
        dqn_returns.append(r)
        print(f"seed {seed}: DQN mean return {r.mean():6.1f}  (min {r.min():.0f})  "
              f"train {train_seconds[-1]:.0f} s", flush=True)
    dqn_returns = np.array(dqn_returns)           # shape (n_seeds, n_eval_episodes)

    means = dqn_returns.mean(axis=1)
    n_pass = int((means >= PASS_RETURN).sum())
    passed = n_pass >= PASS_SEEDS
    out = Path("results")
    out.mkdir(exist_ok=True)
    np.savez(out / "M1_cartpole_smoke.npz", seeds=np.array(SEEDS),
             dqn_returns=dqn_returns, random_returns=random_returns)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (out / "M1_cartpole_smoke.json").write_text(json.dumps(dict(
        env="CartPole-v1", algo="SB3 DQN", total_timesteps=TOTAL_STEPS,
        dqn_kwargs=DQN_KWARGS, seeds=SEEDS, eval_seeds=EVAL_SEEDS,
        pass_return=PASS_RETURN, pass_seeds=PASS_SEEDS, passed=passed,
        dqn_mean_per_seed=[round(float(x), 1) for x in means],
        random_mean=float(random_returns.mean()),
        train_seconds=[round(t, 1) for t in train_seconds],
        date=str(date.today()), git_commit=commit,
    ), indent=2))

    print(f"random policy mean return {random_returns.mean():.1f}")
    print(f"{n_pass}/{len(SEEDS)} seeds reach mean >= {PASS_RETURN}:",
          "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
