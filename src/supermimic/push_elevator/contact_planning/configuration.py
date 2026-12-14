"""World-space contact interfaces. Foot order is FL, FR, RL, RR."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class ContactConfiguration:
    contact_positions: np.ndarray  # Surface points in metres, not sphere centres.
    contact_normals: np.ndarray  # Unit normals into free space.
    contact_mask: np.ndarray
    base_pose: np.ndarray  # XYZ, quaternion WXYZ.
    joint_positions: np.ndarray
    contact_forces: np.ndarray  # World forces on the robot in N.
    feedforward_torques: np.ndarray  # Joint torques in Nm.

    @property
    def pose(self):
        return np.r_[self.base_pose, self.joint_positions]

    def to_dict(self):
        return {key: array.tolist() for key, array in vars(self).items()}

    @classmethod
    def from_dict(cls, record):
        return cls(**{key: np.asarray(record[key]) for key in cls.__dataclass_fields__})


@dataclass
class ContactEvent:
    leg_id: str
    target_position_world: list[float]
    surface_normal_world: list[float]
    target_valid: bool
    contact_start_time: float
    contact_end_time: float

    def to_dict(self):
        return asdict(self) | {"contact_duration": self.contact_end_time - self.contact_start_time}


def rotation(pose):
    return Rotation.from_quat(pose[3:7], scalar_first=True)
