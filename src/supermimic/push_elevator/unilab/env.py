"""UniLab Manager-Based Go2LocoMani and RSL-RL's tensor VecEnv interface."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.base import EnvCfg
from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from unilab.envs.mdp import time_out
from unilab.managers import (
    ActionTerm,
    ActionTermCfg,
    CommandTerm,
    CommandTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

from ..configuration_bank import TaskKey
from ..observations import PRIVILEGED_SIZE, TASK_SIZE
from ..scene import CONFIGS, ROOT, load_config
from ..teacher import approach_goal
from ..terrain import terrain_table
from .curriculum import VelocitySampler
from .model import (
    FEET,
    JOINTS,
    TrainingBank,
    WarpFixtureRows,
    build_model,
    verify_warp_contact_pairs,
)
from .task import TaskState

TASK_NAME = "Go2LocoMani"
DEFAULT_BANK = ROOT / "results/push_elevator_configuration/brace_bank.json.gz"
OBS_WIDTHS = {"proprio": 5 * 42, "task": TASK_SIZE, "privileged": PRIVILEGED_SIZE}


@dataclass(kw_only=True)
class GoalCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (5.0, 5.0)

    def build(self, env):
        return Goal(self, env)


class Goal(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._bootstrap = torch.zeros(env.num_envs, 3, device=env.device)

    @property
    def command(self):
        return self._bootstrap if self._env.task is None else self._env.task.command

    def reset(self, env_ids, *, publish_metrics=True):
        self._env.task.reset(env_ids)
        return {}

    def compute(self, dt):
        task = self._env.task
        tick = (dt > 0) & ~task.mode
        task.timer += tick
        if task.fixed_command is None:
            rows = (tick & (task.timer >= task.window_steps)).nonzero().flatten()
            task._sample_velocity(rows)

    def refresh_reset(self, reset_mask):
        refresh = getattr(self._env.task, "refresh_contacts_on_reset", None)
        if refresh is not None:
            refresh()

    def post_compute_reset(self):
        pass


@dataclass(kw_only=True)
class JointTargetsCfg(ActionTermCfg):
    entity_name: str = "robot"

    def build(self, env):
        return JointTargets(self, env)


class JointTargets(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._bootstrap = torch.zeros(env.num_envs, 12, device=env.device)

    @property
    def action_dim(self):
        return 12

    @property
    def raw_action(self):
        return self._bootstrap if self._env.task is None else self._env.task.action

    def process_actions(self, actions):
        self._env.task.prepare_action(actions)

    def apply_actions(self):
        task = self._env.task
        self._env._control.copy_(task.previous_target.index_select(1, task.actuator_order))

    def reset(self, env_ids=None):
        # The command/reset owner initializes the slew anchor to the new pose.
        pass


def observation(env):
    if env.task is None:
        return torch.zeros(env.num_envs, sum(env.obs_widths.values()), device=env.device)
    return torch.cat(env.task.observation_parts(), -1)


def fallen(env):
    return env.task.fallen()


def reward(env):
    result = env.task.compute_reward()
    if env.task.collector is not None:
        env.task.collector.after_reward(result)
    return result


class Go2LocoMani(ManagerBasedRlEnv):
    def __init__(
        self,
        cfg,
        backend,
        count,
        *,
        phase,
        model,
        terrains,
        config,
        settings,
        fixed_key,
        slope_level,
        bank_path,
        fixed_command,
        reset_kind,
        full_start,
        force_mani,
        task_type,
        task_kwargs,
        nominal_fixtures,
    ):
        self.task = None
        self.bank_path = bank_path
        self.phase = phase
        self.obs_widths = getattr(task_type, "OBS_WIDTHS", OBS_WIDTHS)
        super().__init__(cfg, backend, count)
        velocity = VelocitySampler(settings["loco"], self.device)
        slopes = [fixed_key.slope] if fixed_key else config["curriculum"]["slopes"]
        bank = rows = None
        if phase != "loco":
            bank = TrainingBank(
                bank_path,
                config,
                self.device,
                fixed_key,
                button_curriculum=settings["mani"] if phase == "button" else None,
                nominal_only=phase == "approach_brace" or nominal_fixtures,
            )
            if self.device.type == "cuda":
                rows = WarpFixtureRows(backend, model)
        self.task = task_type(
            self,
            model,
            terrains,
            settings,
            config,
            velocity,
            slopes,
            slope_level,
            bank,
            rows,
            fixed_command,
            reset_kind,
            full_start,
            force_mani,
            **(task_kwargs or {}),
        )
        self.render_model = model
        if phase == "approach_brace":
            self.task.approach_goals = approach_goal(terrain_table(self), settings["approach"])[1:]
        self.overflow = torch.zeros((), dtype=torch.int32, device=self.device)
        self.backend_overflow = None
        if backend.backend_type == "mjwarp":
            import warp as wp

            self.backend_overflow = wp.to_torch(backend._device_data.overflow)

    def close(self):
        try:
            super().close()
        finally:
            if getattr(self, "model_directory", None) is not None:
                self.model_directory.cleanup()

    def _initial_episode_steps(self):
        if self.task.full_start:
            return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        return super()._initial_episode_steps()

    def advance_physics(self, ctrl):
        if self.phase == "loco" and self.task.collector is None:
            report = super().advance_physics(ctrl)
            self._record_overflow()
            return report
        # Presses are millimetres long. Sample qualified threshold/contact
        # pairs at physics rate so a short press cannot vanish between controls.
        for _ in range(self.cfg.sim_substeps):
            report = self.backend.step_tensor(ctrl, nsteps=1)
            self.task.measure(interval_events=True)
            self._record_overflow()
        return report

    def _record_overflow(self):
        if self.backend_overflow is not None:
            self.overflow.bitwise_or_(self.backend_overflow.amax())

    def get_teacher_observation(self):
        parts = self.get_observations()["obs"].split(tuple(self.obs_widths.values()), -1)
        return dict(zip(self.obs_widths, parts, strict=True))

    def get_student_observation(self):
        return dict(
            zip(("proprio", "task"), self.task.observation_parts(student=True), strict=True)
        )

    def on_task_trigger(self, rows, observed_goal):
        self.task.on_task_trigger(rows, observed_goal)

    def reset_goal_memory(self, rows):
        self.task.reset_goal_memory(rows)


def read_settings(path=None):
    return yaml.safe_load(Path(path or CONFIGS / "unilab.yaml").read_text())


def make_env(
    *,
    backend_type="mjwarp",
    num_envs=32,
    phase="loco",
    seed=2026,
    slope=None,
    fixed_key=None,
    fixed_command=None,
    reset_kind=None,
    full_start=False,
    force_mani=False,
    visual=False,
    bank_path=DEFAULT_BANK,
    sim_dt=None,
    settings_path=None,
    settings_overrides=None,
    mjwarp_constraint_capacity=None,
    episode_seconds=None,
    impulse_sensors=False,
    audit_geoms=(),
    track_com=False,
    config=None,
    task_type=TaskState,
    task_kwargs=None,
    nominal_fixtures=False,
):
    config = load_config() if config is None else config
    settings = read_settings(settings_path)
    for section, values in (settings_overrides or {}).items():
        settings[section].update(values)
    if mjwarp_constraint_capacity is not None:
        settings["constraint_capacity"] = mjwarp_constraint_capacity
    slopes = config["curriculum"]["slopes"]
    slope = slopes[0] if slope is None else slope
    if backend_type not in ("mujoco", "mjwarp") or phase not in ("loco", "brace", "button", "approach_brace"):
        raise ValueError("Select mujoco/mjwarp and loco/brace/button/approach_brace")
    if slope not in slopes or (fixed_key is not None and fixed_key.slope not in slopes):
        raise ValueError("Unknown curriculum level")
    if phase == "approach_brace" and settings["approach"]["enable_button_manipulation"]:
        raise ValueError("Approach-brace requires button manipulation disabled")
    if fixed_key is None and backend_type == "mujoco" and phase != "loco":
        fixed_key = TaskKey(slope, config["curriculum"]["nominal_surface_distance"], 0.0, "FL")
    key = None if phase == "loco" else fixed_key or TaskKey(slope, config["curriculum"]["nominal_surface_distance"], 0.0, "FL")
    dt = sim_dt or settings["sim_dt" if phase == "loco" else "mani_sim_dt"]
    ratio = settings["control_dt"] / dt if dt > 0 else -1
    if ratio < 1 or abs(ratio - round(ratio)) > 1e-8:
        raise ValueError("Physics timestep must divide the control period exactly")
    model_directory = TemporaryDirectory(prefix="go2-loco-mani-")
    backend = None
    try:
        xml = Path(model_directory.name) / "go2.xml"
        model, terrains = build_model(
            config, xml, key, dt=dt, visual=visual, impulse_sensors=impulse_sensors,
            audit_geoms=audit_geoms, track_com=track_com,
        )
        if tuple(model.joint(i).name for i in range(1, 13)) != JOINTS:
            raise ValueError("Go2 model joint order changed")
        if model.nu != 12 or any(model.actuator_gainprm[:, 0] != 40.0):
            raise ValueError("Expected the historical 12 position actuators")
        scene = SceneCfg(
            model_file=str(xml),
            default_keyframe_name="init_state",
            entities={
                "robot": EntityCfg(
                    root_body_name="robot/base",
                    joint_names=JOINTS,
                    actuator_names=JOINTS,
                    body_names=("robot/base",),
                    geom_names=FEET,
                )
            },
        )
        cfg = ManagerBasedRlEnvCfg(
            scene=scene,
            seed=seed,
            sim_dt=dt,
            ctrl_dt=settings["control_dt"],
            max_episode_seconds=settings["episode_seconds"] if episode_seconds is None else episode_seconds,
            scale_rewards_by_dt=False,
            finite_validation_interval=settings["ppo"]["steps"],
            mjwarp_nconmax=settings["contact_capacity"],
            mjwarp_njmax=settings["constraint_capacity"],
            observations={
                "policy": ObservationGroupCfg(
                    terms={"loco_mani": ObservationTermCfg(func=observation)},
                    enable_corruption=False,
                )
            },
            actions={"joint_position": JointTargetsCfg()},
            rewards={"task": RewardTermCfg(func=reward, weight=1.0)},
            commands={"goal": GoalCfg()},
            terminations={
                "fall": TerminationTermCfg(func=fallen),
                "timeout": TerminationTermCfg(func=time_out, time_out=True),
            },
        )
        backend = create_backend(
            backend_type,
            cfg.scene,
            num_envs,
            dt,
            base_name="robot/base",
            body_state_required=False,
            **env_backend_kwargs(cfg),
        )
        if backend_type == "mjwarp" and model.npair and "front_foot_ramp_friction" in config["scene"]:
            verify_warp_contact_pairs(backend, model)
        env = Go2LocoMani(
            cfg,
            backend,
            num_envs,
            phase=phase,
            model=model,
            terrains=terrains,
            config=config,
            settings=settings,
            fixed_key=fixed_key,
            slope_level=0 if fixed_key else slopes.index(slope),
            bank_path=bank_path,
            fixed_command=fixed_command,
            reset_kind=reset_kind,
            full_start=full_start,
            force_mani=force_mani,
            task_type=task_type,
            task_kwargs=task_kwargs,
            nominal_fixtures=nominal_fixtures,
        )
        env.model_directory = model_directory
        return env
    except BaseException:
        if backend is not None:
            backend.close()
        model_directory.cleanup()
        raise


@dataclass
class Go2LocoManiCfg(EnvCfg):
    seed: int = 2026
    phase: str = "loco"
    slope: int | None = None


def make_registered_env(cfg, *, num_envs=1, backend_type="mujoco"):
    return make_env(
        backend_type=backend_type,
        num_envs=num_envs,
        phase=cfg.phase,
        seed=cfg.seed,
        slope=cfg.slope,
    )


registry.register_env_config(TASK_NAME, Go2LocoManiCfg)
for _backend in ("mujoco", "mjwarp"):
    registry.register_env(TASK_NAME, make_registered_env, sim_backend=_backend)


class RslGo2Env(VecEnv):
    def __init__(self, env):
        self.unilab = env
        self.num_envs, self.device = env.num_envs, env.device
        self.num_actions = 12
        self.max_episode_length = env.max_episode_length
        self.cfg = {"task": TASK_NAME, "phase": env.phase, "backend": env.backend.backend_type}
        self.episode_length_buf = env.episode_length_buf
        self.steps = 0
        self.last_timing = {}

    def _observations(self, flat):
        widths = self.unilab.obs_widths
        return TensorDict(
            dict(zip(widths, flat.split(tuple(widths.values()), -1), strict=True)),
            batch_size=[self.num_envs],
        )

    def get_observations(self):
        return self._observations(self.unilab.get_observations()["obs"])

    def step(self, actions):
        state = self.unilab.step(actions.contiguous())
        self.last_timing = state.info["timing"]
        self.steps += 1
        extras = {"time_outs": (state.truncated & ~state.terminated).clone()}
        if self.steps % self.unilab.task.cfg["ppo"]["steps"] == 0:
            extras["log"] = self.unilab.task.collect_metrics().copy()
            if int(self.unilab.overflow):
                raise RuntimeError(f"MJWarp buffer overflow mask {int(self.unilab.overflow):#x}")
        return (
            self._observations(state.obs["obs"]),
            state.reward,
            state.terminated | state.truncated,
            extras,
        )
