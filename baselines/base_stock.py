"""Simple rules a real shop would use (no learning).

- Order-up-to ("base-stock") rule: every morning order enough to bring the shelf up to S loaves:
  q = max(0, min(Q, S - total loaves on the shelf)). It ignores the age of the loaves.
- Constant order: always order floor(lam). A weak sanity baseline.

RL idea: a baseline tells us how much a clever policy actually adds. If the simple rule is already
(nearly) optimal, there is little for a learner to find; where it falls short is where RL has something to add.
"""
import numpy as np

from dp.evaluate import policy_value, stationary_distribution


def order_up_to_policy(env, S):
    """Policy array (one order per shelf situation) for the rule with target S."""
    totals = np.array([sum(s) for s in env.states()])
    return np.clip(S - totals, 0, env.Q).astype(int)


def constant_order_policy(env):
    return np.full(len(env.states()), int(np.floor(env.lam)), dtype=int)


def best_base_stock(env, P, R, gamma=0.99, S_values=None):
    """Grid search over S using the exact model.

    For each S we compute the exact discounted value V^pi of the rule (averaged over a uniform start state,
    like env.reset()) and the average daily reward in the long run (the number the spec's pilot table reports).
    We choose S by the discounted value, which is the metric the learning algorithms are judged on.
    """
    S_values = np.arange(0, env.m * env.Q + 1) if S_values is None else np.asarray(S_values)
    idx = np.arange(len(env.states()))
    mean_value, avg_reward = [], []
    for S in S_values:
        pol = order_up_to_policy(env, int(S))
        mean_value.append(policy_value(P, R, pol, gamma).mean())
        avg_reward.append(float(stationary_distribution(P, pol) @ R[idx, pol]))
    mean_value, avg_reward = np.array(mean_value), np.array(avg_reward)
    best_S = int(S_values[np.argmax(mean_value)])
    return {"best_S": best_S, "S_values": S_values, "mean_value": mean_value, "avg_reward": avg_reward,
            "policy": order_up_to_policy(env, best_S)}
