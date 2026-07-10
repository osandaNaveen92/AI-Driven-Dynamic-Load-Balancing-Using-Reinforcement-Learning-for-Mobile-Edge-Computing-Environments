"""
MEC Environment for AI-Driven Dynamic Load Balancing
Matches system model from RP2_Report_122CS0092

Equations implemented:
  Queue evolution   : Eq 3.1  Q_m(t+1) = max(Q_m(t) - C_m, 0) + sum(d_i)
  Load definition   : Eq 3.2  L_m(t) = Q_m(t) / C_m
  Average load      : Eq 3.3  L_bar(t) = (1/M) * sum(L_m)
  Load variance     : Eq 3.4  Var(L) = (1/M) * sum((L_m - L_bar)^2)
  Load growth rate  : Eq 3.5  Delta_L_m(t) = L_m(t) - L_m(t-1)
  Arrival moving avg: Eq 3.6  A_m(t) = (1/W) * sum_{k=t-W+1}^{t} lambda_m(k)
  State             : Eq 3.7  s(t) = [L, DeltaL, A, d_i]
  Action            : Eq 3.8  a(t) in {0, 1, ..., M-1}
  Task delay        : Eq 3.10 D_i(t) = (Q_a(t) + d_i) / C_a
  Reward            : Eq 3.9  R(t) = -(alpha*D + beta*Var + delta*sum|DeltaL|)
"""

import numpy as np
from collections import deque


class MECEnvironment:
    """
    Multi-server Mobile Edge Computing environment.

    Parameters
    ----------
    M : int
        Number of edge servers (default 5)
    W : int
        Sliding window size for arrival trend (default 10)
    alpha, beta, delta : float
        Reward weighting coefficients (Eq 3.9)
    capacities : list or None
        CPU cycles per time slot for each server.
        If None, heterogeneous defaults are used.
    """

    def __init__(self, M=5, W=10, alpha=1.0, beta=0.5, delta=0.3, capacities=None):
        self.M = M
        self.W = W
        self.alpha = alpha
        self.beta = beta
        self.delta = delta

        # Heterogeneous server capacities (CPU cycles per slot) — Eq 3.1
        if capacities is not None:
            self.C = np.array(capacities, dtype=float)
        else:
            # Heterogeneous defaults: servers have different compute power
            self.C = np.array([100.0, 120.0, 80.0, 150.0, 90.0])[:M]

        self.reset()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self):
        """Reset environment to initial state. Returns initial state vector."""
        # Queue workload Q_m(t) — Eq 3.1
        self.Q = np.zeros(self.M, dtype=float)

        # Previous loads for trend computation — Eq 3.5
        self.L_prev = np.zeros(self.M, dtype=float)

        # Arrival history per server for sliding window — Eq 3.6
        # deque of length W stores last W arrival values per server
        self.arrival_history = [deque([0.0] * self.W, maxlen=self.W)
                                 for _ in range(self.M)]

        self.t = 0
        return self._get_state(task_size=0.0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _compute_loads(self):
        """Eq 3.2: L_m(t) = Q_m(t) / C_m"""
        return self.Q / self.C

    def _compute_load_variance(self, L):
        """Eq 3.4: Var(L(t)) = (1/M) * sum((L_m - L_bar)^2)"""
        L_bar = np.mean(L)          # Eq 3.3
        return np.mean((L - L_bar) ** 2)

    def _compute_delta_L(self, L):
        """Eq 3.5: Delta_L_m(t) = L_m(t) - L_m(t-1)"""
        return L - self.L_prev

    def _compute_arrival_avg(self):
        """Eq 3.6: A_m(t) = (1/W) * sum_{k=t-W+1}^{t} lambda_m(k)"""
        return np.array([np.mean(list(self.arrival_history[m]))
                         for m in range(self.M)])

    def _get_state(self, task_size):
        """
        Eq 3.7: s(t) = [L_1..L_M, DeltaL_1..DeltaL_M, A_1..A_M, d_i]
        Returns a flat numpy array of length 3*M + 1
        """
        L = self._compute_loads()
        delta_L = self._compute_delta_L(L)
        A = self._compute_arrival_avg()
        return np.concatenate([L, delta_L, A, [task_size]])

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action, task_size, arrivals_per_server=None):
        """
        Execute one time slot.

        Parameters
        ----------
        action : int
            Server index chosen by the agent (Eq 3.8)
        task_size : float
            CPU cycles required by the incoming task (d_i)
        arrivals_per_server : array-like or None
            Number of task cycles that arrived at each server this slot.
            If None, only the chosen server gets the task.

        Returns
        -------
        next_state : np.ndarray  (Eq 3.7)
        reward     : float       (Eq 3.9)
        info       : dict        (diagnostics)
        """
        assert 0 <= action < self.M, f"Invalid action {action}"

        # --- Record current loads before queue update ---
        L_current = self._compute_loads()

        # --- Task delay before queue update (Eq 3.10) ---
        # D_i(t) = (Q_a(t) + d_i) / C_a
        D_i = (self.Q[action] + task_size) / self.C[action]

        # --- Update arrival history (Eq 3.6) ---
        if arrivals_per_server is None:
            arr = np.zeros(self.M)
            arr[action] = task_size
        else:
            arr = np.array(arrivals_per_server, dtype=float)

        for m in range(self.M):
            self.arrival_history[m].append(arr[m])

        # --- Queue evolution (Eq 3.1) ---
        # Q_m(t+1) = max(Q_m(t) - C_m, 0) + assigned_workload
        self.Q = np.maximum(self.Q - self.C, 0) + arr

        # --- Compute new loads ---
        L_new = self._compute_loads()

        # --- Load growth rate (Eq 3.5) ---
        delta_L = self._compute_delta_L(L_new)

        # --- Load variance (Eq 3.4) ---
        var_L = self._compute_load_variance(L_new)

        # --- Reward (Eq 3.9) ---
        # R(t) = -(alpha * D_i + beta * Var(L) + delta * sum|DeltaL|)
        R = -(self.alpha * D_i
              + self.beta * var_L
              + self.delta * np.sum(np.abs(delta_L)))

        # --- Update previous loads for next step ---
        self.L_prev = L_new.copy()
        self.t += 1

        # --- Build next state (Eq 3.7) ---
        next_state = self._get_state(task_size=0.0)

        info = {
            "t": self.t,
            "loads": L_new.copy(),
            "load_variance": var_L,
            "delta_L": delta_L.copy(),
            "task_delay": D_i,
            "queues": self.Q.copy(),
            "arrival_avg": self._compute_arrival_avg(),
        }

        return next_state, R, info

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def state_dim(self):
        """Dimension of state vector (3*M + 1)"""
        return 3 * self.M + 1

    @property
    def action_dim(self):
        """Number of actions = M"""
        return self.M