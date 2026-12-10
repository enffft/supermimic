"""Batched physical transitions captured at the pre-autoreset reward boundary."""

import math

import torch

from ..contact import PROXY_GEOMS
from ..teacher import flatten_history, task_command
from ..terrain import SURFACES, TerrainContext, terrain_table


def progress_tensor(task):
    return torch.stack(
        (
            task.hold * task.dt,
            task.braced,
            task.approach_memory if task.guided else task.braced_age,
            task.pressed,
            task.wrong,
            task.recover_hold * task.dt,
            task.recovered,
            task.collision_latched,
        ),
        -1,
    )


class Collector:
    def __init__(self, env, actor, config, *, randomization=False):
        self.env, self.task, self.actor, self.cfg = env, env.task, actor, config
        self.terrain = terrain_table(env)
        task = self.task
        self.count = task.displacement.shape[1] + (2 if task.bank is not None else 1)
        self.physical = task.default.new_zeros((task.n, 16))
        self.physical[:, 0] = self.terrain.friction[0, 0]
        self.nominal_friction = float(self.physical[0, 0])
        self.episode = torch.full_like(task.rows, -1)
        self.force = task.default.new_zeros((task.n, SURFACES, len(PROXY_GEOMS), 3))
        self.found = torch.zeros_like(self.force[..., 0], dtype=torch.bool)
        self.peak = task.default.new_zeros((task.n, 2))
        self.start = self.transition = None
        self.ou = task.default.new_zeros((task.n, 12))
        self.ou_rows = torch.zeros_like(task.mode)
        self.noise = False
        self.randomization = randomization
        self.body_columns = task._index(
            [
                int(env.render_model.sensor(f"proxy_{i}_{body}").adr[0]) + j
                for i in range(self.count)
                for body in range(4, len(PROXY_GEOMS))
                for j in range(4)
            ]
        )
        if randomization:
            robot = env.scene["robot"]
            body, _ = robot.find_bodies("robot/base", preserve_order=True)
            feet, _ = robot.find_geoms(r"robot/(FL|FR|RL|RR)_foot_collision", preserve_order=True)
            self.body_ids, self.ipos = robot.bind_body_ipos_write(body, term_name="terrain_context")
            self.geom_ids, self.friction = robot.bind_geom_friction_write(
                feet, term_name="terrain_context"
            )
            self.ipos, self.friction = self.ipos.to(env.device), self.friction.to(env.device)
            self.physical[:, 13:] = (
                (2 * task._rand(task.n, 3) - 1) * config["base_com_offset"] * (~task.mode[:, None])
            )
        task.collector = self

    def _select(self, defaults, rows):
        if defaults.ndim == 2:
            return defaults.expand(rows.numel(), *defaults.shape).clone()
        return defaults.index_select(0, rows).clone()

    def reset_rows(self, rows):
        task = self.task
        self.episode[rows] += 1
        self.ou[rows] = 0
        self.ou_rows[rows] = task._rand(rows.numel()) < self.cfg["ou_env_fraction"]
        if self.randomization:
            robot = self.env.scene["robot"]
            loco = rows[~task.mode[rows]]
            if loco.numel() == 0:
                return
            lo, hi = self.cfg["foot_friction_range"]
            self.physical[loco, 0] = lo + (hi - lo) * task._rand(loco.numel())
            self.physical[loco, 1:13] = (2 * task._rand(loco.numel(), 12) - 1) * self.cfg[
                "encoder_bias"
            ]
            body_ipos = self._select(self.ipos, loco) + self.physical[loco, None, 13:]
            friction = self._select(self.friction, loco)
            friction[..., 0] = self.physical[loco, :1]
            robot.write_body_ipos_to_sim(
                body_ipos, body_ids=self.body_ids, env_ids=loco, term_name="terrain_context"
            )
            robot.write_geom_friction_to_sim(
                friction, geom_ids=self.geom_ids, env_ids=loco, term_name="terrain_context"
            )

    def explore(self, action):
        if not self.noise:
            return action
        task, cfg = self.task, self.cfg
        perturbation = torch.randn(action.shape, device=action.device, generator=task.generator)
        innovation = torch.randn(action.shape, device=action.device, generator=task.generator)
        self.ou.mul_(1 - cfg["ou_theta"] * task.dt).add_(
            innovation, alpha=cfg["ou_noise_std"] * math.sqrt(task.dt)
        )
        noise = torch.where(
            self.ou_rows[:, None], self.ou, cfg["gaussian_noise_std"] * perturbation
        )
        noise = torch.where(task.mode[:, None], cfg["mani_noise_std"] * perturbation, noise)
        return action + noise

    def button_state(self):
        p, v = self.task.qstate()
        n = p.shape[-1] - 19
        return torch.nn.functional.pad(torch.stack((p[:, 19:], v[:, 18:]), -1), (0, 0, 0, 2 - n))

    def context(self, ids, physical):
        context = TerrainContext(*(value[ids] for value in self.terrain))
        friction = torch.cat((physical[:, :1], context.friction[:, 1:]), -1)
        return context._replace(friction=friction)

    def accumulate_substep(self, sensors, foot_pair):
        body_pair = sensors.index_select(1, self.body_columns).reshape(
            self.task.n, self.count, len(PROXY_GEOMS) - 4, 4
        )
        pair = torch.cat((foot_pair, body_pair), -2)
        self.force[:, : self.count].add_(pair[..., 1:])
        self.found[:, : self.count].logical_or_(pair[..., 0] > 0.5)
        self.peak.copy_(torch.maximum(self.peak, self.button_state()[..., 0]))

    def after_reward(self, reward):
        if self.start is None:
            raise RuntimeError(
                "Terrain collector requires Collector.step to pair the action boundary"
            )
        task = self.task
        self.transition = dict(
            self.start,
            next_state=task.current_state.clone(),
            next_button=self.button_state(),
            next_progress=progress_tensor(task),
            next_loading=task.prev_load.clone(),
            clean=task.action.clone(),
            executed=task.executed_action.clone(),
            target=task.previous_target.clone(),
            force=self.force / self.env.cfg.sim_substeps,
            torque=task.torque.clone(),
            task_mode=task.mode.clone(),
            button_contact_force=(
                self.force[:, 2:].sum(-2)
                / self.env.cfg.sim_substeps
                * self.terrain.normal[self.start["context"], None]
            )
            .sum(-1)
            .clamp_min(0),
            found=self.found.clone(),
            peak=self.peak.clone(),
            press=task.pressed & (self.start["progress"][:, 3] < 0.5),
            wrong=task.wrong & (self.start["progress"][:, 4] < 0.5),
            reward=reward.clone(),
            terminated=self.env.reset_terminated.clone(),
            truncated=self.env.reset_time_outs.clone() & ~self.env.reset_terminated,
        )
        if task.guided:
            self.transition["next_front_load"] = task.preferred_support_force.clone()

    @torch.no_grad()
    def step(self, *, noise=True, override_action=None):
        task = self.task
        state = task.pose_state()
        ids = torch.where(task.mode, task.key_index + 1, 0)
        context = self.context(ids, self.physical)
        self.start = {
            "state": state,
            "button": self.button_state(),
            "progress": progress_tensor(task),
            "physical": self.physical.clone(),
            "context": ids,
            "episode": self.episode.clone(),
            "history": task.history.to(torch.float16),
            "command": task.command.clone(),
            "previous_target": task.previous_target.clone(),
            "previous_clean": task.previous_action.clone(),
            "loading": task.prev_load.clone(),
            "alpha": state.new_full((task.n, 1), task.mani_action_alpha),
        }
        if task.guided:
            self.start["front_load"] = task.preferred_support_force.clone()
        self.force.zero_()
        self.found.zero_()
        self.peak.copy_(self.start["button"][..., 0])
        self.transition = None
        self.noise = noise
        guide = task.guidance(state) if task.guided else None
        action = self.actor(
            flatten_history(task.history),
            task_command(state, context, task.command, guide.velocity if guide is not None else None),
        )
        if guide is not None:
            self.start["virtual_command"] = torch.where(task.mode[:, None], guide.velocity, task.command)
        if override_action is not None:
            action = override_action
        try:
            self.env.step(action.contiguous())
            if self.transition is None:
                raise RuntimeError("UniLab did not publish its pre-autoreset transition")
            return self.transition
        finally:
            self.start = None
