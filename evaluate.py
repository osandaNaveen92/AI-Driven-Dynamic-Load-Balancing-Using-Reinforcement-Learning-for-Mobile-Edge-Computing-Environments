"""
Evaluation: Trend-Aware Q-Learning vs Baseline Algorithms
Baselines from Section 3.3.6:
  1. Random Assignment
  2. Round Robin
  3. Least Loaded Server
  4. Greedy Delay Minimization

Traffic scenarios: light, heavy, bursty
Metrics: avg task delay, load variance, load stability
"""

import numpy as np
import json
from mec_env import MECEnvironment
from q_agent import QLearningAgent
from traffic_generator import TrafficGenerator


# ─────────────────────────────────────────────
# Config — must match train.py exactly
# ─────────────────────────────────────────────
M         = 5
W         = 10
SLOTS     = 500
ALPHA     = 1.0
BETA      = 0.5
DELTA     = 0.3
N_BINS    = 5        # MUST match train.py
SCENARIOS = ["light", "heavy", "bursty"]
SEED      = 99


# ─────────────────────────────────────────────
# Baseline policies
# ─────────────────────────────────────────────

def random_policy(env, task_size, rng):
    return rng.randint(env.M)

def round_robin_policy(env, task_size, rr_state):
    action = rr_state[0] % env.M
    rr_state[0] += 1
    return action

def least_loaded_policy(env, task_size):
    return int(np.argmin(env.Q / env.C))

def greedy_delay_policy(env, task_size):
    return int(np.argmin((env.Q + task_size) / env.C))


# ─────────────────────────────────────────────
# Single run evaluation
# ─────────────────────────────────────────────

def evaluate_policy(policy_name, policy_fn, scenario, slots=SLOTS):
    env      = MECEnvironment(M=M, W=W, alpha=ALPHA, beta=BETA, delta=DELTA)
    traffic  = TrafficGenerator(scenario=scenario, seed=SEED)
    rng      = np.random.RandomState(SEED)
    rr_state = [0]

    state = env.reset()
    traffic.reset()

    delays    = []
    variances = []
    loads_log = []

    for _ in range(slots):
        task_size, _ = traffic.generate()

        if policy_name == "Random":
            action = random_policy(env, task_size, rng)
        elif policy_name == "Round Robin":
            action = round_robin_policy(env, task_size, rr_state)
        elif policy_name == "Least Loaded":
            action = least_loaded_policy(env, task_size)
        elif policy_name == "Greedy Delay":
            action = greedy_delay_policy(env, task_size)
        else:
            action = policy_fn(state)

        next_state, reward, info = env.step(action, task_size)
        state = next_state

        delays.append(info["task_delay"])
        variances.append(info["load_variance"])
        loads_log.append(info["loads"].copy())

    return {
        "avg_delay":    float(np.mean(delays)),
        "avg_variance": float(np.mean(variances)),
        "p95_delay":    float(np.percentile(delays, 95)),
        "max_delay":    float(np.max(delays)),
        "delays":       delays,
        "variances":    variances,
        "loads_log":    [l.tolist() for l in loads_log],
    }


# ─────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────

def evaluate_all():
    env_tmp = MECEnvironment(M=M, W=W)
    agent   = QLearningAgent(
        state_dim=env_tmp.state_dim,
        action_dim=env_tmp.action_dim,
        n_bins=N_BINS,   # matches train.py
    )
    agent.load("qtable.pkl")
    agent.epsilon = 0.0

    algorithms = {
        "Trend-Aware RL": lambda s: agent.select_action_greedy(s),
        "Random":         None,
        "Round Robin":    None,
        "Least Loaded":   None,
        "Greedy Delay":   None,
    }

    results = {}

    print("\nEvaluating all algorithms across all traffic scenarios")
    print("=" * 60)

    for scenario in SCENARIOS:
        results[scenario] = {}
        print(f"\nScenario: {scenario.upper()}")
        print(f"{'Algorithm':<20} {'Avg Delay':>12} {'Avg Var':>12} {'P95 Delay':>12}")
        print("-" * 60)

        for name, fn in algorithms.items():
            res = evaluate_policy(name, fn, scenario)
            results[scenario][name] = res
            print(
                f"{name:<20} "
                f"{res['avg_delay']:>12.4f} "
                f"{res['avg_variance']:>12.4f} "
                f"{res['p95_delay']:>12.4f}"
            )

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to eval_results.json")
    return results


if __name__ == "__main__":
    evaluate_all()