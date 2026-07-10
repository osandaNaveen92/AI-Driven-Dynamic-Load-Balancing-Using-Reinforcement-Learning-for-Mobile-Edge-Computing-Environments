"""
Traffic Generator for MEC simulation.
Supports light, heavy, and bursty traffic patterns as described in the report.
"""

import numpy as np


class TrafficGenerator:
    """
    Generates task arrivals for the MEC simulation.

    Scenarios
    ---------
    'light'  : Low Poisson rate (lambda=2 tasks/slot)
    'heavy'  : High Poisson rate (lambda=8 tasks/slot)
    'bursty' : Alternates between quiet and burst periods
    'mixed'  : Randomly switches between light and heavy

    Task sizes are drawn from Uniform[100, 500] CPU cycles.
    """

    def __init__(self, scenario="light", seed=42):
        self.scenario = scenario
        self.rng = np.random.RandomState(seed)
        self.t = 0
        self.burst_period = 20   # slots per burst cycle
        self.burst_on = 10       # slots of high traffic per cycle

    def generate(self):
        """
        Returns
        -------
        task_size : float  — CPU cycles required (d_i)
        base_rate : float  — arrival rate used (for logging)
        """
        if self.scenario == "light":
            rate = 2.0
        elif self.scenario == "heavy":
            rate = 8.0
        elif self.scenario == "bursty":
            phase = self.t % self.burst_period
            rate = 10.0 if phase < self.burst_on else 1.0
        elif self.scenario == "mixed":
            rate = self.rng.choice([2.0, 5.0, 8.0])
        else:
            rate = 2.0

        # Number of tasks this slot (Poisson)
        n_tasks = self.rng.poisson(rate)

        # Task size: single task drawn from Uniform[50, 200] CPU cycles
        # n_tasks controls whether a task arrives this slot (Poisson arrival)
        if n_tasks == 0:
            task_size = 0.0
        else:
            # One task per slot assigned by load balancer; size is random
            task_size = float(self.rng.uniform(50, 200))

        self.t += 1
        return task_size, rate

    def reset(self):
        self.t = 0