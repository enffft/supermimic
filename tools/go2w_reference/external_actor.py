"""Adapter for the public uw_rl_mjlab Go2W policy at the audited commit."""

import hashlib

import numpy as np
import torch
from evaluate_external_native import EXTERNAL_SHA

WEIGHT_SHA = "01d5d2220a2533c1f4acce0c80d5998e7d76ef56b75113ac6c6a17d41a15232d"
OBS_LEGS = ("FR", "FL", "RR", "RL")
ACTION_LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf")
NAMES = ("base_ang_vel", "projected_gravity", "command", "phase",
         "joint_pos", "joint_vel", "wheel_joint_vel", "actions")


def joints(legs):
    return tuple(f"{leg}_{joint}_joint" for leg in legs for joint in JOINTS)


def wheels(legs):
    return tuple(f"{leg}_wheel_joint" for leg in legs)


def default_q(legs):
    return [angle for leg in legs for angle in ((.1 if leg.endswith("R") else -.1), .9, -1.8)]


class ExternalActor:
    def __init__(self, path):
        import onnxruntime as ort

        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA:
                raise ValueError("Expected the audited uw_rl_mjlab Go2W ONNX SHA256")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        if (inp.name, inp.shape, inp.type, out.name, out.shape, out.type) != (
                "obs", [1, 275], "tensor(float)", "actions", [1, 16], "tensor(float)"):
            raise ValueError("Unexpected external Actor input or output")
        names = self.session.get_modelmeta().custom_metadata_map["observation_names"]
        if names.split(",") != list(NAMES):
            raise ValueError("Unexpected external Actor observation order")

    def bind(self, bridge, index):
        return ExternalRollout(self.session, bridge, index)


class ExternalRollout:
    def __init__(self, session, bridge, index):
        self.session, self.index = session, index
        self.data = bridge.robot.data
        env = bridge.env
        self.dt = env.step_dt
        if abs(self.dt - .02) > 1.e-8:
            raise ValueError("External Go2W requires a 50 Hz policy clock")
        self.legs, _ = bridge.robot.find_joints(joints(OBS_LEGS), preserve_order=True)
        self.wheels, _ = bridge.robot.find_joints(wheels(OBS_LEGS), preserve_order=True)
        self.obs_default = self.data.joint_pos.new_tensor(default_q(OBS_LEGS))
        self.target_default = self.data.joint_pos.new_tensor(default_q(ACTION_LEGS))
        self.position = env.action_manager.get_term("joint_pos")
        self.velocity = env.action_manager.get_term("wheel_vel")
        self.leg_order = [joints(ACTION_LEGS).index(n) for n in self.position.target_names]
        self.wheel_order = [wheels(ACTION_LEGS).index(n) for n in self.velocity.target_names]
        n = self.data.joint_pos[index].shape[0]
        self.age = self.data.joint_pos.new_zeros(n, dtype=torch.long)
        self.previous = self.data.joint_pos.new_zeros(n, 16)
        self.history = None

    def reset(self, local_mask=None):
        if local_mask is None:
            self.age.zero_()
            self.previous.zero_()
        else:
            self.age[local_mask] = 0
            self.previous[local_mask] = 0

    def __call__(self, command):
        d, i = self.data, self.index
        # Compute clock in double precision before constructing the float32 input.
        elapsed = self.age.to(torch.float64) * self.dt
        phase = (elapsed.remainder(.6) * (2. * np.pi / .6))
        phase = torch.stack((phase.sin(), phase.cos()), -1).to(command.dtype)
        phase *= torch.linalg.vector_norm(command, dim=1, keepdim=True) >= .1
        terms = (d.root_link_ang_vel_b[i], d.projected_gravity_b[i], command, phase,
                 d.joint_pos[i][:, self.legs] - self.obs_default,
                 d.joint_vel[i][:, self.legs], d.joint_vel[i][:, self.wheels], self.previous)
        if self.history is None:
            self.history = [term[:, None].expand(-1, 5, -1).clone() for term in terms]
        else:
            reset = (self.age == 0)[:, None, None]
            self.history = [torch.where(reset, term[:, None], torch.cat((buf[:, 1:], term[:, None]), 1))
                            for buf, term in zip(self.history, terms)]
        obs = torch.cat([buf.flatten(1) for buf in self.history], 1).cpu().numpy()
        if not np.isfinite(obs).all():
            raise FloatingPointError("External Actor observation is non-finite")
        rows = [self.session.run(["actions"], {"obs": row[None]})[0] for row in obs]
        raw = np.concatenate(rows)
        if not np.isfinite(raw).all():
            raise FloatingPointError("External Actor output is non-finite")
        self.previous = torch.as_tensor(raw, device=command.device)
        self.age += 1
        legs = (self.target_default + .5 * self.previous[:, :12])[:, self.leg_order]
        wheel = (35. * self.previous[:, 12:]).clamp(-35., 35.)[:, self.wheel_order]
        # Invert the common action terms' affine transforms. The environment
        # still applies its normal actuator model and any common target limits.
        return torch.cat((self.encode(self.position, legs), self.encode(self.velocity, wheel)), 1)

    def encode(self, term, target):
        scale, offset = term.scale, term.offset
        scale = scale[self.index] if isinstance(scale, torch.Tensor) else scale
        offset = offset[self.index] if isinstance(offset, torch.Tensor) else offset
        return (target - offset) / scale


def external_entry(path):
    return {"path": str(path.resolve()), "sha256": WEIGHT_SHA, "iteration": "External-Go2W",
            "source": EXTERNAL_SHA, "dt": .02, "external": ExternalActor(path)}
