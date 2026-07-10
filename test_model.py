"""
Quick smoke test — verifies all components work correctly.
Run this first before training.
"""

import numpy as np
from mec_env import MECEnvironment
from q_agent import QLearningAgent
from traffic_generator import TrafficGenerator


def test_environment():
    print("=" * 50)
    print("TEST 1: MECEnvironment")
    print("=" * 50)

    env = MECEnvironment(M=5, W=10)
    state = env.reset()

    print(f"State dim     : {env.state_dim}  (expected {3*5+1} = 16)")
    print(f"Action dim    : {env.action_dim} (expected 5)")
    print(f"State shape   : {state.shape}")
    print(f"Capacities    : {env.C}")
    print(f"Initial state : {np.round(state, 3)}")

    # One step
    state, reward, info = env.step(action=2, task_size=300.0)
    print(f"\nAfter step (action=2, task_size=300):")
    print(f"  Loads         : {np.round(info['loads'], 3)}")
    print(f"  Load variance : {info['load_variance']:.4f}")
    print(f"  Delta_L       : {np.round(info['delta_L'], 3)}")
    print(f"  Task delay    : {info['task_delay']:.4f}")
    print(f"  Reward        : {reward:.4f}")
    print(f"  Queues        : {np.round(info['queues'], 1)}")
    print("PASS\n")


def test_agent():
    print("=" * 50)
    print("TEST 2: QLearningAgent")
    print("=" * 50)

    env   = MECEnvironment(M=5, W=10)
    agent = QLearningAgent(state_dim=env.state_dim, action_dim=env.action_dim)
    state = env.reset()

    action = agent.select_action(state)
    print(f"Selected action : {action}  (valid range 0-4)")
    assert 0 <= action < 5, "Invalid action"

    next_state, reward, info = env.step(action, task_size=200.0)
    agent.update(state, action, reward, next_state)

    print(f"Q-table size    : {len(agent.Q)} states (after 1 update)")
    agent.decay_epsilon()
    print(f"Epsilon after decay : {agent.epsilon:.4f}")
    print("PASS\n")


def test_traffic():
    print("=" * 50)
    print("TEST 3: TrafficGenerator")
    print("=" * 50)

    for scenario in ["light", "heavy", "bursty", "mixed"]:
        gen = TrafficGenerator(scenario=scenario, seed=0)
        sizes = [gen.generate()[0] for _ in range(100)]
        print(f"  {scenario:8s}: mean={np.mean(sizes):7.1f}  max={np.max(sizes):8.1f}  zeros={sum(s==0 for s in sizes)}")
    print("PASS\n")


def test_short_training():
    print("=" * 50)
    print("TEST 4: Short Training Loop (10 episodes)")
    print("=" * 50)

    env     = MECEnvironment(M=5, W=10)
    agent   = QLearningAgent(state_dim=env.state_dim, action_dim=env.action_dim)
    traffic = TrafficGenerator(scenario="mixed", seed=0)

    for ep in range(10):
        state = env.reset()
        traffic.reset()
        total_reward = 0

        for _ in range(50):
            task_size, _ = traffic.generate()
            action = agent.select_action(state)
            next_state, reward, info = env.step(action, task_size)
            agent.update(state, action, reward, next_state)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()

    print(f"Q-table states explored : {len(agent.Q)}")
    print(f"Final epsilon           : {agent.epsilon:.4f}")
    print(f"Last episode reward     : {total_reward:.2f}")
    print("PASS\n")


if __name__ == "__main__":
    test_environment()
    test_agent()
    test_traffic()
    test_short_training()
    print("All tests passed!")