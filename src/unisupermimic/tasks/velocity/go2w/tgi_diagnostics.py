"""CPU-only, same-snapshot physical and model rollouts for TGI diagnostics."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from unisupermimic.rl.algos.supermimic.geometry import (
    flatten_state,
    matvec,
    quat_to_mat,
)
from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig, SuperMimicLearner
from unisupermimic.rl.algos.supermimic.networks import Critic

from .config import load_config
from .contract import LAYOUT, TGI_PROFILES, mixed_torque
from .env import make_go2w_env
from .reward_core import velocity_reward_total
from .tgi_atlas import box_name, terrain_domain_boundary
from .tgi_contacts import CONTACT_NAMES, WHEELS, contact_labels
from .tgi_curriculum import physical_success
from .tgi_logging import REWARD_DIAGNOSTIC_TERMS
from .traversal import success_proxy, wheel_centers


def checkpoint_environment(checkpoint, saved):
    """Restore the exact task configuration and verify the control contract."""
    contract = saved.get("task_contract", {})
    profile = TGI_PROFILES.get(contract.get("schema"))
    if profile is None:
        raise ValueError("Expected a Go2W TGI checkpoint with named actuator routing")
    override_path = Path(checkpoint).parent / "env_overrides.json"
    overrides = saved.get("env_overrides")
    if overrides is None:
        overrides = json.loads(override_path.read_text()) if override_path.is_file() else ()
    task = load_config(profile, overrides)
    task.collector_tensor_device = "cpu"
    env = make_go2w_env(task, 1, "mujoco")
    if env.supermimic_contract != contract:
        env.close()
        env.backend.close()
        raise ValueError("Checkpoint task contract differs. Restore its original environment overrides")
    return env


def inference_learner(env, saved):
    """Build only inference networks. No optimizer, replay or large GPU allocation."""
    cfg = SuperMimicConfig(**saved["args"])
    learner = object.__new__(SuperMimicLearner)
    learner.cfg = cfg
    learner.device = torch.device("cpu")
    learner.mdp = env.supermimic_mdp
    learner.state_layout = LAYOUT
    learner.terrain_dim = learner.mdp.terrain_feature_dim
    learner.grounded = True
    learner.pi = learner._make_policy()
    learner.pi.load_state_dict(saved["pi"], strict=True)
    learner.pi.eval().requires_grad_(False)
    if "wm" in saved:
        learner.wm = learner._make_world_model()
        learner.wm.load_state_dict(saved["wm"], strict=True)
        learner.wm.eval().requires_grad_(False)
    if "critic" in saved and "value_normalization" in saved:
        critic_input = saved["critic"]["norm.mean"].numel()
        learner.critic = Critic(critic_input, hidden=cfg.critic_hidden)
        learner.critic.load_state_dict(saved["critic"], strict=True)
        learner.critic.eval().requires_grad_(False)
        learner.value_mean = saved["value_normalization"]["mean"]
        learner.value_std = saved["value_normalization"]["std"]
    return learner


@dataclass(frozen=True)
class PhysicalSnapshot:
    integration: np.ndarray
    state: tuple
    history: torch.Tensor
    action: torch.Tensor
    goal: torch.Tensor
    context: torch.Tensor
    domain: torch.Tensor
    origin: torch.Tensor
    target: torch.Tensor
    step: int
    success_hold: torch.Tensor
    success_peak: torch.Tensor
    in_channel: torch.Tensor
    wheel_contact: torch.Tensor


class NativeProbe:
    """Native CPU MuJoCo reference with complete mjSTATE_INTEGRATION snapshots."""

    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, env, learner):
        self.env, self.mdp, self.learner = env, env.supermimic_mdp, learner
        self.model = env.get_playback_model(0)
        if isinstance(self.model, (str, Path)):
            self.model = mujoco.MjModel.from_xml_path(str(self.model))
        self.data = mujoco.MjData(self.model)
        self.term = env.command_manager.get_term("velocity")
        control = env.action_manager.get_term("mixed")
        self.q_index = control.q_indices.numpy()
        self.v_index = control.v_indices.numpy()
        self.root_q = self.term.root_q.numpy()
        self.root_v = self.term.root_v.numpy()
        joint_to_logical = {
            self.model.joint(joint).id: i for i, joint in enumerate(self.term.robot.joint_names)
        }
        self.actuator_order = [joint_to_logical[int(j)] for j in self.model.actuator_trnid[:, 0]]
        self.sensor_indices = np.asarray(
            [np.arange(int(self.model.sensor(name).adr[0]), int(self.model.sensor(name).adr[0]) + 4)
             for name in CONTACT_NAMES]
        )
        self.front_wheels = {self.model.geom(name).id for name in WHEELS[:2]}

    def state(self):
        root = torch.tensor(self.data.qpos[self.root_q], dtype=torch.float32)[None]
        vel = torch.tensor(self.data.qvel[self.root_v], dtype=torch.float32)[None]
        rotation = quat_to_mat(root[:, 3:])
        return (
            root[:, :3], rotation, vel[:, :3], matvec(rotation, vel[:, 3:]),
            torch.tensor(self.data.qpos[self.q_index], dtype=torch.float32)[None],
            torch.tensor(self.data.qvel[self.v_index], dtype=torch.float32)[None],
        )

    def integration(self):
        packed = np.empty(mujoco.mj_stateSize(self.model, self.spec))
        mujoco.mj_getState(self.model, self.data, packed, self.spec)
        return packed

    def restore(self, snapshot):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, snapshot.integration, self.spec)

    def start(self, domain, level, goal, *, seed=None):
        self.term.curriculum.enabled = False
        self.term.curriculum.coverage_level.fill_(-1)
        self.term.command_domain.fill_(domain)
        self.term.curriculum.terrain_type.fill_(max(0, domain - 1))
        self.term.curriculum.terrain_level.fill_(level)
        if seed is not None:
            self.term.sampler.rng.manual_seed(seed)
        self.env.reset(seed=seed)
        env_state = self.env.backend.get_state_views(("qpos", "qvel"), device="cpu")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = env_state["qpos"][0].numpy()
        self.data.qvel[:] = env_state["qvel"][0].numpy()
        mujoco.mj_forward(self.model, self.data)
        state = self.state()
        action = torch.zeros(1, 16)
        context = self.term.xi.clone()
        obs = self.mdp.obs(state, action, context, self.term.f)
        return PhysicalSnapshot(
            self.integration(), state, obs[:, None].expand(-1, self.learner.cfg.hist, -1).clone(),
            action, (self.term.g.clone() if goal is None else torch.as_tensor(goal, dtype=torch.float32).reshape(1, 3)), context,
            self.term.command_domain.clone(), self.term._origins[:, :2].clone(),
            self.term.traversal.clone(), 0, self.term.success_hold.clone(), self.term.success_peak.clone(),
            self.term.curriculum.in_channel.clone(), torch.zeros(1, 4, dtype=torch.bool),
        )

    def front_riser_contact(self, domain, level):
        if domain not in (4, 6):
            return False
        box = self.model.geom(box_name(level, domain, 0)).id
        return any(
            (box == c.geom1 and c.geom2 in self.front_wheels)
            or (box == c.geom2 and c.geom1 in self.front_wheels)
            for c in self.data.contact
        )

    @torch.no_grad()
    def advance(self, snapshot, action):
        previous = snapshot.state
        action = action.clamp(-1, 1)
        sensors = []
        for _ in range(round(self.mdp.control.dt / self.model.opt.timestep)):
            q = torch.tensor(self.data.qpos[self.q_index], dtype=torch.float32)[None]
            qd = torch.tensor(self.data.qvel[self.v_index], dtype=torch.float32)[None]
            torque = mixed_torque(q, qd, action, self.mdp.control, self.mdp.default_q, self.mdp.limits)
            self.data.ctrl[:] = torque[0, self.actuator_order].numpy()
            mujoco.mj_step(self.model, self.data)
            sensors.append(self.data.sensordata[self.sensor_indices].copy())
        state = self.state()
        data = torch.tensor(np.stack(sensors), dtype=torch.float32)
        nonwheel = data[:-1, 4:]
        active = nonwheel[..., 0] > 0
        finite = torch.isfinite(nonwheel).all(-1)
        earlier_peak = torch.where(
            active & finite, nonwheel[..., 1:].norm(dim=-1), 0.0
        ).amax().reshape(1)
        cfg = self.mdp.grounding
        labels = contact_labels(
            data[-1:], state[1], snapshot.wheel_contact, torch.tensor([snapshot.step == 0]),
            state[2][:, 2], cfg, earlier=(earlier_peak, finite.all().reshape(1)),
        )
        fell = self.mdp.hard_termination(state)
        border = terrain_domain_boundary(state[0], snapshot.domain, snapshot.origin)
        fell &= ~((snapshot.domain == 0) & border)
        command = SimpleNamespace(
            traversal=snapshot.target, success_hold=snapshot.success_hold.clone(),
            curriculum=SimpleNamespace(
                in_channel=snapshot.in_channel, episode_fall=torch.zeros_like(fell),
                episode_collision=torch.zeros_like(fell),
            ),
        )
        crossed = physical_success(command, state, labels, fell)
        light, severe = labels["nonwheel_collision"].unbind(-1)
        reward = self.mdp.reward_transition(
            previous, state, snapshot.goal, action, snapshot.action, traversal=snapshot.target,
            success_peak=snapshot.success_peak, command_domain=snapshot.domain,
            measured_success=crossed, collision=light.float(), severe_collision=severe.float(),
        )
        frame = torch.tensor([snapshot.step + 1], dtype=torch.long)
        obs = self.mdp.obs(state, action, snapshot.context, frame)
        history = torch.cat((snapshot.history[:, 1:], obs[:, None]), 1)
        next_snapshot = PhysicalSnapshot(
            self.integration(), state, history, action, snapshot.goal, snapshot.context,
            snapshot.domain, snapshot.origin, snapshot.target, snapshot.step + 1,
            command.success_hold, torch.maximum(snapshot.success_peak, success_proxy(state, snapshot.target)),
            snapshot.in_channel & ((state[0][:, 1] - snapshot.origin[:, 1]).abs()
                                   < self.term.cfg.curriculum.lane_half_width),
            labels["wheel_contact"],
        )
        seconds = cfg.flat_seconds if int(snapshot.domain) == 0 else cfg.terrain_seconds
        ended = fell | border | severe | crossed | (next_snapshot.step >= round(seconds / self.mdp.control.dt))
        return next_snapshot, reward, bool(ended[0]), labels

    @torch.no_grad()
    def real_rollout(self, start, horizon, initial_action=None, fixed_actions=None):
        self.restore(start)
        snap = start
        results = []
        for step in range(horizon):
            if step == 0 and initial_action is not None:
                action = initial_action
            elif fixed_actions is not None:
                action = fixed_actions[:, step]
            else:
                action = self.learner.pi(snap.history, snap.goal)
            snap, reward, ended, labels = self.advance(snap, action)
            results.append((snap, reward, labels, ended))
            if ended:
                break
        return results


def imagined_rollout(learner, snapshot, horizon, action, *, fixed_actions=None, survival_weights=None):
    mdp = learner.mdp
    state, history, previous = snapshot.state, snapshot.history, snapshot.action
    states, predecessors, actions, previous_actions, collision = [], [], [], [], []
    context = mdp.normalize_context(snapshot.context)
    goal = snapshot.goal
    for i in range(horizon):
        if i:
            action = learner.pi(history, goal) if fixed_actions is None else fixed_actions[:, i]
        action = action.clamp(-1, 1)
        predecessors.append(state)
        previous_actions.append(previous)
        state, aux = learner._wm_step_aux(state, action, context)
        collisions = aux.get("nonwheel_collision")
        collision.append(action.new_zeros((1, 2)) if collisions is None else collisions.sigmoid())
        states.append(state)
        actions.append(action)
        if fixed_actions is None:
            frame = torch.tensor([snapshot.step + i + 1])
            obs = mdp.obs(state, action, snapshot.context, frame)
            history = torch.cat((history[:, 1:], obs[:, None]), 1)
        previous = action

    def stack(trace):
        return tuple(torch.cat(items) for items in zip(*trace, strict=True))

    trajectory = stack(states)
    collision = torch.cat(collision)
    start = dict(
        command_domain=snapshot.domain, traversal=snapshot.target, success_peak=snapshot.success_peak
    )
    terms = mdp.terms(
        stack(predecessors), trajectory, goal.expand(horizon, -1), torch.cat(actions),
        torch.cat(previous_actions), collision=collision[:, 0] * (1 - collision[:, 1]),
        severe_collision=collision[:, 1], **mdp.imagination_reward_kwargs(start, horizon),
    )
    reward = mdp.control.dt * velocity_reward_total(terms)
    frames = torch.arange(snapshot.step + 1, snapshot.step + 1 + horizon)
    geom_done = mdp.soft_termination(trajectory, frames)
    done = torch.maximum(geom_done, collision[:, 1])
    done = torch.where(mdp.imagination_boundary(trajectory[0], start, horizon), 1.0, done)
    weights = (1 - done.detach()).cumprod(0) if survival_weights is None else survival_weights
    before = torch.cat((weights.new_ones(1), weights[:-1]))
    discount = learner.cfg.gamma ** torch.arange(horizon)
    cumulative = (reward * before * discount).sum()
    bootstrap = cumulative.new_zeros(())
    if hasattr(learner, "critic"):
        value = learner.critic(learner._critic_input(state, frames[-1:], context, goal))
        bootstrap = (value * learner.value_std + learner.value_mean).squeeze()
        bootstrap = bootstrap * weights[-1] * learner.cfg.gamma**horizon
    return {
        "trajectory": trajectory, "reward": cumulative, "bootstrap": bootstrap,
        "survival_weights": weights,
        "terms": {
            key: (terms.get(key, torch.zeros_like(reward)) * before * discount).sum() * mdp.control.dt
            for key in REWARD_DIAGNOSTIC_TERMS
        },
    }


def measured_rollout_tensors(rows):
    trajectory = torch.stack([flatten_state(snap.state)[0] for snap, _, _, _ in rows])[None]
    actions = torch.stack([snap.action[0] for snap, _, _, _ in rows])[None]
    return trajectory, actions


def physical_response_vector(state):
    """Wheel-centre XYZ, base vertical velocity and signed roll for detailed probes."""
    rotation = state[1]
    roll = torch.atan2(rotation[..., 2, 1], rotation[..., 2, 2])
    return torch.cat((wheel_centers(state).flatten(-2), state[2][..., 2:3], roll[..., None]), -1)
