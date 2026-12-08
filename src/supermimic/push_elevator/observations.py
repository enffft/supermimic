"""Teacher current geometry and Student task-trigger-frame goal memory."""

from dataclasses import dataclass, field

import numpy as np

TASK_SIZE = 12
PRIVILEGED_SIZE = 19


@dataclass
class GoalMemory:
    initial_goal: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))

    def reset_goal_memory(self):
        self.initial_goal.fill(0.0)

    def on_task_trigger(self, observed_goal):
        observed_goal = np.asarray(observed_goal, dtype=np.float32)
        if observed_goal.shape != (7,) or not np.isfinite(observed_goal).all():
            raise ValueError(
                "Expected finite trigger-frame button xyz, surface normal xyz and distance"
            )
        self.initial_goal[:] = observed_goal


def task_observation(manipulation, velocity, geometry, leg):
    if manipulation:
        return np.r_[np.zeros(3), 1.0, geometry, leg].astype(np.float32)
    return np.r_[velocity, np.zeros(9)].astype(np.float32)
