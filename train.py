"""
Training script for Trend-Aware Q-Learning MEC Load Balancer.
Run: python train.py
"""

import pickle
import numpy as np
import json
from mec_env import MECEnvironment
from q_agent import QLearningAgent
from traffic_generator import TrafficGenerator


# ─────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────
M           = 5        # edge servers
W           = 10       # sliding window (Eq 3.6)
EPISODES    = 2000     # training episodes
SLOTS       = 300      # time slots per episode
ALPHA       = 1.0      # reward: delay weight
BETA        = 0.5      # reward: variance weight
DELTA       = 0.3      # reward: trend penalty weight
ETA         = 0.2      # Q-learning rate (Eq 3.11)
GAMMA       = 0.95     # discount factor (Eq 3.11)
EPSILON     = 1.0      # initial exploration
EPSILON_MIN = 0.05
EPSILON_DEC = 0.997    # slower decay — more exploration time
N_BINS      = 5        # system pressure bins
SCENARIO    = "mixed"  # train on mixed traffic for generalization
SEED        = 42


def train():
    env     = MECEnvironment(M=M, W=W, alpha=ALPHA, beta=BETA, delta=DELTA)
    agent   = QLearningAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        eta=ETA, gamma=GAMMA,
        epsilon=EPSILON,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DEC,
        n_bins=N_BINS,
    )
    traffic = TrafficGenerator(scenario=SCENARIO, seed=SEED)

    history = {
        "episode_reward":   [],
        "episode_avg_delay":    [],
        "episode_avg_variance": [],
        "epsilon": [],
    }

    print("Training Trend-Aware Q-Learning Agent")
    print(f"M={M}, W={W}, Episodes={EPISODES}, Slots={SLOTS}")
    print(f"Reward weights: alpha={ALPHA}, beta={BETA}, delta={DELTA}")
    print(f"Learning rate eta={ETA}, discount gamma={GAMMA}")
    print("─" * 60)

    for ep in range(EPISODES):
        state = env.reset()
        traffic.reset()

        ep_reward   = 0.0
        ep_delay    = 0.0
        ep_variance = 0.0

        for _ in range(SLOTS):
            task_size, _ = traffic.generate()
            action = agent.select_action(state)
            next_state, reward, info = env.step(action, task_size)
            agent.update(state, action, reward, next_state)

            state        = next_state
            ep_reward   += reward
            ep_delay    += info["task_delay"]
            ep_variance += info["load_variance"]

        agent.decay_epsilon()

        history["episode_reward"].append(ep_reward / SLOTS)
        history["episode_avg_delay"].append(ep_delay / SLOTS)
        history["episode_avg_variance"].append(ep_variance / SLOTS)
        history["epsilon"].append(agent.epsilon)

        if (ep + 1) % 200 == 0:
            print(
                f"Ep {ep+1:5d} | "
                f"Avg Reward: {ep_reward/SLOTS:8.4f} | "
                f"Avg Delay: {ep_delay/SLOTS:6.4f} | "
                f"Load Var: {ep_variance/SLOTS:.4f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"States: {len(agent.Q)}"
            )

    agent.save("qtable.pkl")

    # Save Q-table via pickle as requested
    with open("trained_qtable.pkl", "wb") as f:
        pickle.dump(agent.Q, f)
    print(f"Q-table saved — {len(agent.Q)} states")

    with open("training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\nTraining complete.")
    print(f"Q-table size: {len(agent.Q)} unique states visited")
    return agent, history


if __name__ == "__main__":
    train()