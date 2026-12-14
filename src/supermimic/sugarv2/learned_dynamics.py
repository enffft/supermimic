"""Independent M1 feedforward from deployment proprioception at 50 Hz."""

from pathlib import Path

import torch
from torch import nn

from supermimic.kinematics.rotations import projected_gravity, quat_apply_inverse
from supermimic.robots.spec import M1_ARM_JOINTS, M1_JOINTS
from supermimic.sugarv2.ball_teacher import QD, WHEELS, Q
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, TORQUE_JOINT_NAMES
from supermimic.sugarv2.dynamic_priors import OFFSET_LIMIT_RAD

LEGS = tuple(i for i in TORQUE_INDICES if M1_JOINTS[i] not in M1_ARM_JOINTS)
ARMS = tuple(i for i in TORQUE_INDICES if M1_JOINTS[i] in M1_ARM_JOINTS)
OBSERVATION_NAMES = (
    *(f"{name}_{axis}" for name in ("gravity", "linear_m_s", "angular_rad_s") for axis in "xyz"),
    *(f"position_rad/{M1_JOINTS[i]}" for i in LEGS),
    *(f"velocity_rad_s/{M1_JOINTS[i]}" for i in LEGS),
    *(f"velocity_rad_s/{M1_JOINTS[i]}" for i in WHEELS),
    *(f"position_rad/{M1_JOINTS[i]}" for i in ARMS),
    *(f"velocity_rad_s/{M1_JOINTS[i]}" for i in ARMS),
    "jaw_slide_m",
    "jaw_slide_m_s",
)
PROPRIO_DIM = len(OBSERVATION_NAMES)
SCHEMA = "m1_proprioceptive_feedforward"


def proprioception(root, positions, velocities):
    """Root has a wxyz orientation and world-frame linear and angular velocities."""
    quat = root[..., 3:7]
    return torch.cat(
        (
            projected_gravity(quat),
            quat_apply_inverse(quat, root[..., 7:10]),
            quat_apply_inverse(quat, root[..., 10:13]),
            positions[..., list(LEGS)],
            velocities[..., list(LEGS)],
            velocities[..., list(WHEELS)],
            positions[..., list(ARMS)],
            velocities[..., list(ARMS)],
            positions[..., len(M1_JOINTS) :].mean(-1, keepdim=True),
            velocities[..., len(M1_JOINTS) :].mean(-1, keepdim=True),
        ),
        dim=-1,
    )


def physical_proprioception(state):
    return proprioception(state[..., :13], state[..., Q], state[..., QD])


def history_indices(rows, birth, frames):
    offsets = torch.arange(1 - frames, 1, device=rows.device)
    return (rows[:, None] + offsets).maximum(birth[:, None])


class ProprioHistory:
    def __init__(self, frames):
        self.frames = frames
        self.window = None

    def push(self, observation, reset=None):
        if self.window is None:
            self.window = observation[:, None].expand(-1, self.frames, -1).clone()
        else:
            self.window = torch.cat((self.window[:, 1:], observation[:, None]), dim=1)
            if reset is not None:
                self.window = torch.where(reset[:, None, None], observation[:, None], self.window)
        return self.window


class DynamicsNetwork(nn.Module):
    def __init__(self, frames, center, scale, offset_scale, kp):
        super().__init__()
        if frames not in (1, 4):
            raise ValueError("Expected a single frame or four contiguous proprioceptive frames")
        self.frames = frames
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("offset_scale", torch.as_tensor(offset_scale, dtype=torch.float32))
        self.register_buffer("kp", torch.as_tensor(kp, dtype=torch.float32))
        self.head = nn.Sequential(
            nn.Linear(frames * PROPRIO_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, len(TORQUE_INDICES)),
        )

    def forward(self, observation):
        """Predict equivalent forward torque in N m before execution projection."""
        if observation.shape[-2:] != (self.frames, PROPRIO_DIM):
            raise ValueError("Unexpected proprioceptive history shape")
        features = ((observation - self.center) / self.scale).flatten(-2)
        return self.head(features) * self.offset_scale * self.kp

    def limited(self, observation):
        raw = self(observation)
        finite = torch.isfinite(raw).all()
        if raw.device.type == "cpu":
            if not bool(finite):
                raise FloatingPointError("Non-finite Dynamics Network compensation")
        else:
            torch._assert_async(finite, "Non-finite Dynamics Network compensation")
        bound = self.kp * OFFSET_LIMIT_RAD
        return raw.clamp(-bound, bound), raw.abs() > bound

    def save(self, path, metadata):
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "schema": SCHEMA,
                "frames": self.frames,
                "state": self.state_dict(),
                "observation": OBSERVATION_NAMES,
                "joints": TORQUE_JOINT_NAMES,
                "metadata": metadata,
            },
            temporary,
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path, device="cpu", *, kp=None):
        saved = torch.load(path, map_location=device, weights_only=True)
        if (saved["schema"], saved["observation"], saved["joints"]) != (
            SCHEMA,
            OBSERVATION_NAMES,
            TORQUE_JOINT_NAMES,
        ):
            raise ValueError(
                "Dynamics checkpoint has an incompatible joint or observation contract"
            )
        state = saved["state"]
        if kp is not None and not torch.equal(state["kp"].cpu(), torch.as_tensor(kp).cpu()):
            raise ValueError("Dynamics checkpoint and controller position gains differ")
        model = cls(saved["frames"], *(state[k] for k in ("center", "scale", "offset_scale", "kp")))
        model.load_state_dict(state)
        return model.to(device).eval().requires_grad_(False), saved["metadata"]


class DynamicsRuntime:
    """Own the per-environment history of a frozen inference model."""

    def __init__(self, model):
        self.model = model
        self.history = ProprioHistory(model.frames)

    @torch.inference_mode()
    def predict(self, observation, reset=None):
        window = self.history.push(observation, reset)
        return self.model.limited(window.to(self.model.kp.device))

    def __call__(self, state, reset):
        return self.predict(physical_proprioception(state), reset)[0].to(state.device)
