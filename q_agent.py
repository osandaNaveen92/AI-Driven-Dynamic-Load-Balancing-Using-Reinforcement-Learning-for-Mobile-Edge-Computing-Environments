"""
Trend-Aware Q-Learning Agent for MEC Load Balancing
Implements Eq 3.11: Q(s,a) <- (1-eta)*Q(s,a) + eta*(R + gamma*max_a' Q(s',a'))

Key fix: compact rank-based state discretization so the agent
actually revisits states enough to learn a good policy.
"""

import numpy as np
import pickle
import os


class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    State encoding (compact rank-based):
      - Combined rank of each server (load rank + trend rank)
      - Task size bucket (small/medium/large)
      - System pressure bucket (avg load level)

    This keeps the state space small enough for tabular Q-learning
    while preserving the trend-awareness that is the model's
    core contribution over reactive baselines.

    Parameters
    ----------
    state_dim    : int   — length of raw state vector (3*M + 1)
    action_dim   : int   — number of servers M
    eta          : float — learning rate (Eq 3.11)
    gamma        : float — discount factor (Eq 3.11)
    epsilon      : float — initial exploration rate
    epsilon_min  : float — minimum exploration rate
    epsilon_decay: float — multiplicative decay per episode
    n_bins       : int   — bins for system pressure feature
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        eta=0.2,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        n_bins=5,
    ):
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.eta        = eta
        self.gamma      = gamma
        self.epsilon    = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_bins     = n_bins

        # Hash-based Q-table: state_key (tuple) -> Q-values (ndarray)
        self.Q = {}

    # ------------------------------------------------------------------
    # State discretization — compact rank-based encoding
    # ------------------------------------------------------------------
    def _discretize(self, state):
        """
        Compact state key that captures the trend-aware signal.

        Instead of binning all 16 raw features (enormous space),
        we compute:
          combined_rank[m] = rank_by_load[m] + rank_by_trend[m]
        This tells the agent which servers are both loaded AND
        heating up — exactly the trend-aware insight from Eq 3.5/3.6.
        """
        M   = (self.state_dim - 1) // 3
        L   = state[:M]       # current loads   (Eq 3.2)
        dL  = state[M:2*M]    # load trends     (Eq 3.5)
        d_i = state[3*M]      # incoming task size

        # Rank servers: 0 = best (least loaded / cooling), M-1 = worst
        load_ranks  = np.argsort(np.argsort(L)).astype(int)
        trend_ranks = np.argsort(np.argsort(dL)).astype(int)

        # Combined avoidance score — trend-aware key signal
        combined       = load_ranks + trend_ranks
        combined_ranks = tuple(np.argsort(np.argsort(combined)).tolist())

        # Task size: 0=small(<67), 1=medium, 2=large(>133)
        task_bucket = int(np.clip(d_i / 200.0, 0, 0.999) * 3)

        # System pressure: average load level (0..n_bins-1)
        avg_pressure = int(np.clip(np.mean(L) / 2.0, 0, 0.999) * self.n_bins)

        return combined_ranks + (task_bucket, avg_pressure)

    def _get_q_values(self, state_key):
        """Return Q-values for a state, initializing to zeros if unseen."""
        if state_key not in self.Q:
            self.Q[state_key] = np.zeros(self.action_dim)
        return self.Q[state_key]

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        key = self._discretize(state)
        return int(np.argmax(self._get_q_values(key)))

    def select_action_greedy(self, state):
        """Pure greedy — used during evaluation."""
        key = self._discretize(state)
        return int(np.argmax(self._get_q_values(key)))

    # ------------------------------------------------------------------
    # Q-learning update (Eq 3.11)
    # ------------------------------------------------------------------
    def update(self, state, action, reward, next_state):
        """
        Q(s,a) <- (1-eta)*Q(s,a) + eta*(R + gamma * max_a' Q(s',a'))
        Reward is scaled up so Q-values diverge meaningfully.
        """
        s_key  = self._discretize(state)
        s_next = self._discretize(next_state)

        # Scale reward so Q-values have enough range to learn from
        scaled_reward = reward * 10.0

        q_sa       = self._get_q_values(s_key)[action]
        q_next_max = np.max(self._get_q_values(s_next))

        td_target = scaled_reward + self.gamma * q_next_max
        td_error  = td_target - q_sa

        self._get_q_values(s_key)[action] += self.eta * td_error

    # ------------------------------------------------------------------
    # Epsilon decay
    # ------------------------------------------------------------------
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------
    def save(self, path="qtable.pkl"):
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "epsilon": self.epsilon}, f)
        print(f"Q-table saved to {path} ({len(self.Q)} states)")

    def load(self, path="qtable.pkl"):
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.Q       = data["Q"]
            self.epsilon = data["epsilon"]
            print(f"Q-table loaded from {path} ({len(self.Q)} states)")