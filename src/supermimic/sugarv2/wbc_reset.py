"""Training-only reference and simulated-state resets for the M1 WBC."""

import json

import numpy as np
import torch
from mjlab.managers import EventTermCfg

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.contact_gait import gait_command, gait_progress
from supermimic.sugarv2.student import file_sha256


ROW_WIDTH = 13 + 2 * len(M1_JOINTS) + 3
POOL_CAPACITY = 2048


def load_physical_states(path, prior_hash, device):
    manifest = json.loads(path.with_name("manifest.json").read_text())
    sha = file_sha256(path)
    if manifest["pool_sha256"] != sha or manifest["prior_sha256"] != prior_hash:
        raise ValueError("The physical reset pool does not match its manifest or V3 reference archive")
    with np.load(path, allow_pickle=False) as archive:
        states = archive["states"]
    if (states.shape != (manifest["states"], ROW_WIDTH) or not 0 < len(states) <= POOL_CAPACITY
            or not np.isfinite(states).all() or not np.allclose(np.linalg.norm(states[:, 3:7], axis=1), 1.)):
        raise ValueError("Invalid physical WBC reset states")
    return torch.as_tensor(states, dtype=torch.float32, device=device), sha


def diagonal_reference_frames(contact, twist):
    """Select swing interiors with at least 60 ms of the same mask on each side."""
    if contact.shape[1] < 7:
        empty = torch.empty(0, dtype=torch.long, device=contact.device)
        return empty, empty
    diagonal = (contact.sum(dim=-1) == 2) & (
        (contact[..., 0] & contact[..., 3]) | (contact[..., 1] & contact[..., 2])
    )
    interior = (diagonal & gait_command(twist))[:, 3:-3].clone()
    for offset in (0, 1, 2, 4, 5, 6):
        shifted = contact[:, offset:offset + interior.shape[1]]
        interior &= (contact[:, 3:-3] == shifted).all(dim=-1)
    clip, frame = interior.nonzero(as_tuple=True)
    return clip, frame + 3


class WbcReset:
    """Mix standing starts with RSI and progressively reuse stable simulation states."""

    def __init__(self, prior, nominal, count, probability, seed, *, balanced_tasks, use_pool):
        clip, frame = diagonal_reference_frames(prior["contact_mask"], prior["twist"])
        if not len(frame):
            raise ValueError("No active diagonal interiors in the reference archive")
        self.reference_count = len(frame)
        self.roots = torch.cat((
            prior["root_pos_w"][clip, frame], prior["root_quat_w"][clip, frame],
            prior["root_lin_vel_w"][clip, frame], prior["root_ang_vel_w"][clip, frame],
        ), dim=-1)
        self.roots[:, :2] = 0.
        self.positions = prior["joint_pos"][clip, frame]
        self.velocities = prior["joint_vel"][clip, frame]
        self.twists = prior["twist"][clip, frame]
        self.rng = torch.Generator(device=self.roots.device).manual_seed(seed)
        self.nominal = nominal
        self.probability = probability
        self.kind = torch.zeros(count, dtype=torch.long, device=self.roots.device)
        self.command = self.twists.new_zeros((count, 3))
        self.eligible = torch.ones_like(self.kind, dtype=torch.bool)
        if balanced_tasks:
            base_end = round(.40 * count)
            self.eligible[base_end:base_end + max(1, round(.25 * count))] = False
        self.use_pool = use_pool
        self.bank = self.roots.new_empty((POOL_CAPACITY, ROW_WIDTH))
        self.inserted = 0
        self.reset_counts = torch.zeros(3, dtype=torch.long, device=self.roots.device)
        self.joint_ids = None

    @property
    def pool_size(self):
        return min(self.inserted, len(self.bank))

    def seed_pool(self, states):
        self.bank[:len(states)] = states
        self.inserted = len(states)

    def configure(self, cfg):
        # Run after reset_scene_to_default and before observation history is filled.
        def reset(env, env_ids):
            self.reset(env, env_ids)

        cfg.events["wbc_state_reset"] = EventTermCfg(func=reset, mode="reset")

    def reset(self, env, env_ids):
        device = self.roots.device
        draws = torch.rand((len(env_ids), 2), device=device, generator=self.rng)
        selected = (draws[:, 0] < self.probability) & self.eligible[env_ids]
        self.kind[env_ids] = 0
        self.reset_counts[0] += (~selected).sum()
        ids = env_ids[selected]
        if not len(ids):
            return
        robot = env.scene["robot"]
        if self.joint_ids is None:
            self.joint_ids = robot.find_joints(M1_JOINTS, preserve_order=True)[0]
        index = torch.randint(len(self.roots), (len(ids),), device=device, generator=self.rng)
        root = self.roots[index]
        pos = self.positions[index]
        vel = self.velocities[index]
        twist = self.twists[index]
        self.kind[ids] = 1
        if self.use_pool and self.pool_size:
            pool = draws[selected, 1] < .75 * min(1., self.pool_size / 256)
            index = torch.randint(self.pool_size, (len(ids),), device=device, generator=self.rng)
            root[pool], pos[pool], vel[pool], twist[pool] = self.bank[index[pool]].split(
                (13, len(M1_JOINTS), len(M1_JOINTS), 3), dim=-1,
            )
            self.kind[ids[pool]] = 2
        self.command[ids] = twist
        self.reset_counts[1] += (self.kind[ids] == 1).sum()
        self.reset_counts[2] += (self.kind[ids] == 2).sum()
        root[:, :3] += env.scene.env_origins[ids]
        robot.write_root_state_to_sim(root, ids)
        robot.write_joint_state_to_sim(pos, vel, joint_ids=self.joint_ids, env_ids=ids)

    def collect(self, env, command, actual, age, safe_support):
        """Save periodically spaced states with confirmed support and signed progress."""
        if not self.use_pool or self.joint_ids is None:
            return
        # Require at least 300 ms of physics since reset and a settled command.
        periodic = (env.episode_length_buf % 8 == 0) & (env.episode_length_buf >= 16)
        steady_tcp = command[:, 6:9].norm(dim=-1) < .025
        eligible = safe_support & periodic & (age > .30) & steady_tcp
        eligible &= gait_progress(command, actual) >= .40
        eligible &= ((actual[:, :3] - command[:, :3]).abs() <
                     command.new_tensor((.12, .065, .15))).all(dim=-1)
        ids = eligible.nonzero(as_tuple=True)[0]
        if not len(ids):
            return
        data = env.scene["robot"].data
        # The compact command sampler starts seeded episodes with the nominal arm goal.
        ids = ids[(command[ids, 3:6] - self.nominal).norm(dim=1) < .015]
        if not len(ids):
            return
        root = torch.cat((data.root_link_pose_w[ids], data.root_link_vel_w[ids]), dim=-1)
        root[:, :2] = 0.
        root[:, 2] -= env.scene.env_origins[ids, 2]
        idx = (torch.arange(len(ids), device=ids.device) + self.inserted) % len(self.bank)
        self.bank[idx] = torch.cat((root, data.joint_pos[ids][:, self.joint_ids],
                                    data.joint_vel[ids][:, self.joint_ids], command[ids, :3]), dim=-1)
        self.inserted += len(ids)
