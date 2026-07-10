"""
realtime_agent.py
Loads the trained Q-table and responds to NS-3 in real time.
Reads:  ns3_state.txt   (written by NS-3 each time slot)
Writes: ns3_action.txt  (read by NS-3 to assign the task)
"""

import numpy as np
import pickle
import time
import os
import sys

STATE_FILE  = "/home/osanda1072/ns-allinone-3.42/ns-3.42/ns3_state.txt"
ACTION_FILE = "/home/osanda1072/ns-allinone-3.42/ns-3.42/ns3_action.txt"
REWARD_FILE = "/home/osanda1072/ns-allinone-3.42/ns-3.42/ns3_reward.txt"
LOG_FILE    = "realtime_log.csv"

NUM_SERVERS = 3
BINS        = 5

# ── Load trained Q-table ─────────────────────────────────────────
with open("trained_qtable.pkl", "rb") as f:
    Q_table = pickle.load(f)

print(f"Loaded Q-table with {len(Q_table)} states")
print("Waiting for NS-3 to start...\n")

# ── Discretisation (must match training exactly) ─────────────────
def discretise(state: np.ndarray) -> tuple:
    M = NUM_SERVERS
    L  = state[:M]
    T  = state[M:2*M]
    A  = state[2*M:3*M]
    di = state[-1]
    return (
        tuple(np.digitize(L,  np.linspace(0, 3,  BINS))) +
        tuple(np.digitize(T,  np.linspace(-1, 1, BINS))) +
        tuple(np.digitize(A,  np.linspace(0, 10, BINS))) +
        (int(np.digitize(di, [5, 15])),)
    )

def get_action(state: np.ndarray) -> int:
    key = discretise(state)
    if key in Q_table:
        return int(np.argmax(Q_table[key]))
    else:
        # Unseen state — fall back to least loaded
        loads = state[:NUM_SERVERS]
        return int(np.argmin(loads))

# ── State file parser ────────────────────────────────────────────
def read_state() -> np.ndarray:
    """
    NS-3 writes:  time L0 L1 L2 Q0 Q1 Q2 dL0 dL1 dL2 A0 A1 A2 di
    We read it and build the same state vector as training.
    """
    with open(STATE_FILE, "r") as f:
        parts = f.read().strip().split()
    if len(parts) < 14:
        return None
    # Skip time (parts[0])
    L  = [float(parts[1]),  float(parts[2]),  float(parts[3])]
    dL = [float(parts[7]),  float(parts[8]),  float(parts[9])]
    A  = [float(parts[10]), float(parts[11]), float(parts[12])]
    di = float(parts[13])
    return np.array(L + dL + A + [di], dtype=np.float32)

# ── Main loop ────────────────────────────────────────────────────
log = open(LOG_FILE, "w")
log.write("slot,action,L0,L1,L2,reward\n")

slot      = 0
last_mtime = 0

print("Agent running. Press Ctrl+C to stop.\n")
print(f"{'Slot':>5} | {'Action':>6} | {'Loads':>25} | {'Q-state':>8}")
print("-" * 60)

while True:
    try:
        # Wait for NS-3 to write a new state (file modification time changes)
        while True:
            if os.path.exists(STATE_FILE):
                mtime = os.path.getmtime(STATE_FILE)
                if mtime != last_mtime:
                    last_mtime = mtime
                    break
            time.sleep(0.001)   # poll every 1ms

        # Read state
        state = read_state()
        if state is None:
            continue

        # Get action from trained Q-table
        action = get_action(state)

        # Write action for NS-3 to read
        with open(ACTION_FILE, "w") as f:
            f.write(str(action) + "\n")

        # Read reward if available
        reward = 0.0
        if os.path.exists(REWARD_FILE):
            try:
                with open(REWARD_FILE) as f:
                    reward = float(f.read().strip())
            except:
                pass

        # Log
        L = state[:NUM_SERVERS]
        key = discretise(state)
        known = "known" if key in Q_table else "unseen"
        print(f"{slot:>5} | Server {action}  | "
              f"[{L[0]:.3f}, {L[1]:.3f}, {L[2]:.3f}] | {known}")
        log.write(f"{slot},{action},{L[0]},{L[1]},{L[2]},{reward}\n")
        log.flush()
        slot += 1

    except KeyboardInterrupt:
        print("\nAgent stopped.")
        break
    except Exception as e:
        print(f"Error at slot {slot}: {e}")
        time.sleep(0.01)

log.close()
print(f"\nLog saved to {LOG_FILE}")