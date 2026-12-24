"""Records InvertedPendulum-v5 trajectories from Gymnasium for the Swift tests to replay.

pip install "gymnasium[mujoco]==1.4.0" mujoco==4.2.0
python Scripts/generate-traces.py > Tests/GymnazoMuJoCoTests/Fixtures/inverted-pendulum-v5.json
"""

import json
import math

import gymnasium
import mujoco
import numpy as np


def balance(state, _):
    x, angle, velocity, angular_velocity = state
    return 0.2 * x + 0.4 * velocity + 4.0 * angle + 0.8 * angular_velocity


TRACES = {
    # A feedback controller that keeps the pole up.
    "balance": ([0.005, -0.008], [0.009, 0.002], 200, balance),
    # Varied forces, some outside the control range, that let the pole swing.
    "swing": ([0.0, 0.01], [0.0, 0.0], 150, lambda _, i: 4.0 * math.sin(0.37 * i)),
    # Full force into the end of the rail, so the joint limits push back.
    "rail": ([0.0, 0.0], [0.0, 0.0], 100, lambda _, i: 3.0),
}


def record(env, qpos, qvel, steps, policy):
    env.reset(seed=0)
    env.set_state(np.array(qpos), np.array(qvel))
    state = np.concatenate([qpos, qvel])
    trace = {"qpos": qpos, "qvel": qvel, "actions": [], "states": [], "rewards": [], "terminated": []}
    for index in range(steps):
        action = np.array([policy(state, index)], dtype=np.float32)
        state, reward, terminated, _, _ = env.step(action)
        trace["actions"].append(float(action[0]))
        trace["states"].append(state.tolist())
        trace["rewards"].append(float(reward))
        trace["terminated"].append(bool(terminated))
    return trace


env = gymnasium.make("InvertedPendulum-v5").unwrapped
print(
    json.dumps(
        {
            "gymnasium": gymnasium.__version__,
            "mujoco": mujoco.__version__,
            "traces": {name: record(env, *trace) for name, trace in TRACES.items()},
        }
    )
)
