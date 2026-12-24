"""SuperMimic training over the injected environment and MDP protocols."""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from unilab.base.contracts.env import EnvProtocol

from unisupermimic.rl.contracts.layout import StateLayout
from unisupermimic.rl.contracts.supermimic import (
    SUPERMIMIC_STATE_KEY,
    SUPERMIMIC_TRANSITION_KEY,
    DirectGoalMdpProtocol,
    State,
    get_supermimic_mdp,
)
from unisupermimic.rl.logging import SuperMimicLogger

from . import networks
from .geometry import unflatten_state
from .networks import Critic, Policy, WorldModel, mlp
from .optim import MuonAdam
from .replay import ReplayBuffer


@dataclass
class SuperMimicConfig:
    iterations: int = 320_000
    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    goal_frames: int = 10
    goal_mode: str = "encoded"
    hist: int = 10
    z_dim: int = 32
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    wm_structured: bool = False
    policy_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden: tuple[int, ...] = (256, 128)
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    lr: float = 4e-4
    pi_opt: str = "muon"
    wm_opt: str = "muon"
    no_sync: bool = True
    pi_ema: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    no_critic: bool = False
    warmup_steps: int = 64
    wm_only_iters: int = 500
    lr_decay_iters: int = 250_000
    ckpt_every: int = 2000
    successful_actor_fraction: float = 0.0
    contact_sampling: tuple[float, ...] = (0.50, 0.25, 0.125, 0.125)
    severe_archive_capacity: int = 0
    numbered_ckpt_every: int | None = 0  # None disables numbered copies.
    log_every: int = 50
    log_backend: str = "tensorboard"
    seed: int = 0
    amp: str = "bf16"
    compile: bool = True
    test_hidden_dims: tuple[int, ...] | None = None
    profile: bool = False
    init_actor_from: str | None = None
    init_wm_from: str | None = None
    driver_enabled: bool = False
    terrain_training: bool = False  # explicit opt-in, including no-scan ablation
    terrain_conditioning: bool = False
    terrain_sensor_grad: bool = True
    critic_terrain_conditioning: bool = False  # privileged scan at each predicted pose
    actor_lr_scale: float = 1.0
    actor_ramp_iters: int = 0
    critic_warmup_iters: int = 0
    checkpoint_replay: bool = False
    strict_finite: bool = False
    command_start_weights: tuple[float, ...] | None = None
    actor_domain_weights: tuple[float, ...] | None = None
    history_capacity: int = 0
    history_fraction: float = 0.5
    wm_lr_scale: float = 1.0
    reference_tracking: bool = False


_LOG_FIELDS = (
    "iteration",
    "wall_h",
    "sim_steps",
    "wm_loss",
    "wm_err8",
    "pi_loss",
    "v_loss",
    "imag_rew",
    "pi_gradnorm",
    "imag_survival",
    "sim_rew",
    "ep_len",
    "ep_ret_norm",
    "term_frac",
    "it_per_s",
    "lr",
)

# ROCm's flattened small-matrix bmm path is numerically unreliable above a batch
# boundary (~32x4096 rollout); chunk the geometry-heavy reward/critic inputs
# there. Other backends keep a single fused call so their hot path is unchanged.
_SAFE_GEOMETRY_BATCH = 4096 if getattr(torch.version, "hip", None) is not None else 0


def _empty_stats() -> dict[str, list[torch.Tensor]]:
    return {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


class SuperMimicLearner:
    def __init__(
        self,
        env: EnvProtocol,
        cfg: SuperMimicConfig,
        log_dir: str | Path,
        device: str | torch.device | None = None,
        backend: str = "",
    ):
        if cfg.amp not in ("none", "bf16"):
            raise ValueError(f"amp must be 'none' or 'bf16', got {cfg.amp!r}")
        if cfg.utd <= 0:
            raise ValueError("utd must be positive")
        if cfg.pi_opt not in ("adam", "muon"):
            raise ValueError(f"pi_opt must be 'adam' or 'muon', got {cfg.pi_opt!r}")
        if cfg.wm_opt not in ("adam", "muon"):
            raise ValueError(f"wm_opt must be 'adam' or 'muon', got {cfg.wm_opt!r}")
        if cfg.test_hidden_dims is not None and not cfg.test_hidden_dims:
            raise ValueError("test_hidden_dims must be nonempty when provided")

        self.env = env
        self.cfg = cfg
        if cfg.goal_mode not in ("encoded", "direct"):
            raise ValueError("goal_mode must be encoded or direct")
        if cfg.goal_mode == "direct" and (cfg.goal_frames != 1 or cfg.test_hidden_dims is not None):
            raise ValueError(
                "direct mode requires goal_frames=1 and explicit production network widths"
            )
        self.backend = backend
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.env_device = torch.device(env.device)
        self.device = self.env_device if device is None else torch.device(device)
        # HOST_BRIDGE backends (e.g. MuJoCo) keep env tensors on CPU while the
        # learner may run on an accelerator (MPS on macOS); when the two differ,
        # the learner works on its own MDP copy and bridges tensors at the env
        # boundary. On CUDA/ROCm the devices always match and nothing changes.
        self._bridged = self.device != self.env_device
        mdp = get_supermimic_mdp(env)
        self.mdp = mdp.to(self.device) if self._bridged else mdp
        if cfg.goal_mode == "direct" and not isinstance(self.mdp, DirectGoalMdpProtocol):
            raise TypeError("direct goals require DirectGoalMdpProtocol")
        self.state_layout = getattr(
            self.mdp, "state_layout", StateLayout.legacy(self.mdp.num_joints)
        )
        validate_config = getattr(self.mdp, "validate_learner_config", None)
        if validate_config is not None:
            validate_config(cfg)
        generated_terrain = (
            getattr(getattr(getattr(env, "cfg", None), "scene", None), "terrain", None) is not None
        )
        if cfg.critic_terrain_conditioning and (
            cfg.goal_mode != "direct" or getattr(self.mdp, "terrain", None) is None
        ):
            raise ValueError(
                "Terrain critic requires direct goals and a collision-aligned heightfield"
            )
        if generated_terrain and cfg.goal_mode == "direct":
            if (
                not cfg.reference_tracking
                and (not cfg.terrain_training or getattr(self.mdp, "terrain", None) is None)
            ):
                raise ValueError(
                    "Go2 terrain training is gated: requires explicit opt-in and collision-aligned terrain MDP"
                )
        if cfg.terrain_conditioning and (
            cfg.goal_mode != "direct" or getattr(self.mdp, "terrain", None) is None
        ):
            raise ValueError("Terrain WM requires Go2 direct mode and a bound heightfield")
        self.profile_ms: dict[str, list[float]] = {}
        self.grounded = bool(getattr(self.mdp, "grounding", None))
        self.terrain_dim = getattr(self.mdp, "terrain_feature_dim", 77)
        if self.grounded and (cfg.horizon not in (8, 16, 32) or cfg.wm_window != 8):
            raise ValueError("Go2W V1 supports H8/H16/H32 and WM window 8")
        if self.grounded and not 0 <= cfg.successful_actor_fraction < 1:
            raise ValueError("Historical Actor start fraction must lie in [0, 1)")

        # TF32 only pays off for fp32 (amp="none") training: under bf16 autocast
        # the heavy GEMMs already run in bf16, while on ROCm a TF32 bmm over the
        # misaligned strided views produced by unflatten_state triggers per-call
        # rocBLAS kernel selection costing ~100 ms per call.
        torch.backends.cuda.matmul.allow_tf32 = cfg.amp == "none"
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" else None
        networks.RunningNorm.no_sync = cfg.no_sync

        self.wm = self._make_world_model().to(self.device)
        self.pi = self._make_policy().to(self.device)
        self.collection_driver = None
        self.initialization = {"actor": "fresh", "wm": "fresh", "critic": "fresh"}
        if (cfg.init_actor_from is not None or cfg.init_wm_from is not None) and (
            self.state_layout != StateLayout.legacy(self.mdp.num_joints)
        ):
            raise ValueError(
                "Cross-layout actor/WM initialization is unsupported; use exact task resume"
            )
        if cfg.init_actor_from is not None:
            if cfg.goal_mode != "direct":
                raise ValueError(
                    "Actor-only initialization is implemented only for Go2 direct mode"
                )
            from unisupermimic.tasks.velocity.go2.checkpoint import initialize_actor

            self.initialization["actor"] = initialize_actor(
                self.pi, cfg.init_actor_from, env.supermimic_contract
            )
        if cfg.init_wm_from is not None:
            self._initialize_world_model(cfg.init_wm_from)
        self.critic = Critic(self._critic_input_dim(), hidden=cfg.critic_hidden).to(self.device)
        if cfg.test_hidden_dims is not None:
            self.critic.net = mlp(self.critic.norm.mean.numel(), cfg.test_hidden_dims, 1).to(
                self.device
            )
        self.pi_avg = None
        if cfg.pi_ema > 0:
            # Polyak average of the policy weights; checkpoints and evaluation use it while the
            # raw ``self.pi`` keeps being trained. Buffers (running normalizers) are averaged too.
            self.pi_avg = AveragedModel(
                self.pi,
                multi_avg_fn=get_ema_multi_avg_fn(cfg.pi_ema),
                use_buffers=True,
            )
        fused_adam = self.device.type == "cuda"
        if cfg.wm_opt == "muon":
            self.opt_wm = MuonAdam(
                self.wm,
                [self.wm.net],
                lr=cfg.lr,
                betas=(0.9, 0.999),
                fused=fused_adam,
            )
        else:
            self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr, fused=fused_adam)
        if cfg.pi_opt == "muon":
            self.opt_pi = MuonAdam(
                self.pi,
                ([self.pi.dec] if cfg.goal_mode == "direct" else [self.pi.enc, self.pi.dec]),
                lr=cfg.lr,
                betas=(0.9, 0.95),
                fused=fused_adam,
            )
        else:
            self.opt_pi = torch.optim.Adam(
                self.pi.parameters(), lr=cfg.lr, betas=(0.9, 0.95), fused=fused_adam
            )
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr, fused=fused_adam)
        self._v_mean = torch.zeros((), device=self.device)
        self._v_std = torch.ones((), device=self.device)
        self._v_ema = 0.01
        self._v_init = False

        contact_fields = {}
        if self.grounded:
            from unisupermimic.tasks.velocity.go2w.tgi_contacts import (
                REPLAY_FIELDS,
                SEVERE_REPLAY_FIELDS,
            )

            contact_fields = REPLAY_FIELDS | (SEVERE_REPLAY_FIELDS if cfg.severe_archive_capacity else {})
        self.buffer = ReplayBuffer(
            cfg.buffer_steps,
            env.num_envs,
            self.device,
            num_joints=self.mdp.num_joints,
            state_layout=self.state_layout,
            context_dim=self.mdp.context_dim,
            goal_dim=self.mdp.goal_frame_dim if cfg.goal_mode == "direct" else 0,
            command_metadata=getattr(getattr(env, "cfg", None), "commands", {}).get(
                "velocity", None
            )
            is not None
            and getattr(env.cfg.commands["velocity"], "sampling_mode", "legacy_stage")
            == "terrain_adaptive",
            terrain_metadata=cfg.checkpoint_replay
            and generated_terrain
            and cfg.goal_mode == "direct",
            level_count=getattr(
                getattr(env, "command_manager", None).get_term("velocity").cfg,
                "terrain_max_level",
                7,
            )
            + 1
            if getattr(env, "command_manager", None) is not None
            else 8,
            domain_count=8 if getattr(self.mdp, "unified", False) else 6,
            extra_fields=(
                {
                    **(
                        {
                            "traversal": (10, torch.float32),
                            "target_id": ((), torch.long),
                            "success_peak": ((), torch.float32),
                        }
                        if getattr(self.mdp, "unified", False)
                        else {}
                    ),
                    **contact_fields,
                    **(
                        {"traversal_success": ((), torch.bool)}
                        if getattr(self.mdp, "unified", False)
                        else {}
                    ),
                    **(
                        {
                            "collection_source": ((), torch.int8),
                            "reference_clip": ((), torch.int16),
                            "reference_frame": ((), torch.int32),
                            "reference_phase": ((), torch.int8),
                            "reference_valid": ((), torch.bool),
                            "reference_finished": ((), torch.bool),
                            "actor_skill_success": ((), torch.bool),
                        }
                        if getattr(env, "reference_collection", None) is not None
                        else {}
                    ),
                }
                if getattr(self.mdp, "unified", False)
                or contact_fields
                or getattr(env, "reference_collection", None) is not None
                else None
            ),
            history_capacity=cfg.history_capacity,
            history_fraction=cfg.history_fraction,
            history_window=cfg.wm_window,
            contact_sampling=cfg.contact_sampling if self.grounded else None,
            severe_archive_capacity=cfg.severe_archive_capacity if self.grounded else 0,
        )
        if self.buffer.history is not None:
            import hashlib

            from unisupermimic.tasks.velocity.go2w.world_model import dynamics_contract

            self.buffer.history.protocol = hashlib.sha256(
                json.dumps(dynamics_contract(env.supermimic_contract), sort_keys=True).encode()
            ).hexdigest()
        self.obs_hist = torch.zeros(env.num_envs, cfg.hist, self.mdp.obs_dim, device=self.device)
        self.err_floor = torch.cat(
            (
                torch.full((3,), 3e-3),
                torch.full((3,), 5e-3),
                torch.full((3,), 2e-2),
                torch.full((3,), 5e-2),
                torch.full((self.state_layout.joint_position_dim,), 3e-3),
                torch.full((self.state_layout.joint_velocity_dim,), 5e-2),
            )
        ).to(self.device)

        self.motion_prior = None
        self.motion_prior_weight = 0.0
        self.motion_prior_diagnostics = False
        self.actor_domain_weights = cfg.actor_domain_weights
        self.on_iteration = None  # Optional validation/guard callback; one shared train loop.
        self.stop_requested = False
        self.extra_state = {}
        self.update_counts = {"wm": 0, "actor": 0, "critic": 0}
        self.step_accumulator = 0.0
        self.resume_mode = "new_run"
        self.iteration = 0
        self.sim_steps = 0
        self.wall_time = 0.0
        self.stats = _empty_stats()
        self._wm_rollout_fn = self._compile(self._wm_rollout)
        self._wm_err_fn = self._compile(self._wm_err)
        self._imag_step_fn = self._compile(self._imag_step)
        self._reward_term_fn = self._compile(self._reward_term)
        self._critic_input_fn = self._compile(self._critic_input)

        with (self.log_dir / "args.json").open("w", encoding="utf-8") as stream:
            json.dump(asdict(cfg), stream, indent=2)
        (self.log_dir / "initialization.json").write_text(json.dumps(self.initialization, indent=2))

    def _initialize_world_model(self, path):
        import hashlib

        values = torch.load(path, map_location=self.device, weights_only=True)
        source_contract = values.get("task_contract")
        target_contract = getattr(self.env, "supermimic_contract", None)
        source_args = values.get("args", {})
        if not source_contract or not target_contract:
            raise ValueError("WM initialization requires explicit UniLab task protocol metadata")
        for key in ("actor", "joints", "context", "action", "sim_dt", "ctrl_dt", "state"):
            if source_contract.get(key) != target_contract.get(key):
                raise ValueError(f"WM protocol mismatch: {key}")
        # Explicitly permit only the known nominal flat -> audited same Go2 model.
        # Absolute XY is absent from phi(s); the known flat vertical datum is zero.
        from unisupermimic.tasks.velocity.go2.contract import MODEL

        if source_contract.get("model_sha256") != hashlib.sha256(MODEL.read_bytes()).hexdigest():
            raise ValueError("WM expansion supports only the known nominal UniLab flat robot")
        if source_contract.get("terrain") is not None or source_args.get(
            "terrain_conditioning", False
        ):
            raise ValueError("WM expansion source must be an unconditioned flat UniLab model")
        if (
            tuple(source_args.get("wm_hidden", ())) != tuple(self.cfg.wm_hidden)
            or bool(source_args.get("wm_structured", False)) != self.cfg.wm_structured
        ):
            raise ValueError("WM widths or integration protocol differ")
        if not self.cfg.terrain_conditioning:
            raise ValueError(
                "WM-only transfer is reserved for explicit terrain expansion; use resume for flat"
            )
        source = WorldModel(
            hidden=self.cfg.wm_hidden,
            num_joints=self.mdp.num_joints,
            state_layout=self.state_layout,
            context_dim=self.mdp.context_dim,
            structured=self.cfg.wm_structured,
        ).to(self.device)
        source.load_state_dict(values["wm"], strict=True)
        self.wm.initialize_from_flat(source)
        self.initialization["wm"] = {
            "path": str(Path(path).resolve()),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "method": "same_UniLab_protocol; appended_zero_columns; fresh_optimizer",
        }

    def set_collection_driver(self, driver):
        if not self.cfg.driver_enabled or self.cfg.goal_mode != "direct":
            raise ValueError("Driver requires explicit Go2 opt-in")
        from unisupermimic.tasks.velocity.go2.contract import DEFAULT_Q, JOINTS

        from .driver import DriverActionContract

        expected = DriverActionContract(tuple(JOINTS), tuple(DEFAULT_Q), 0.25, 0.02, 40.0, 1.0, 1.0)
        if driver.contract != expected:
            raise ValueError("Driver joint/default/scale/PD/frequency/coordinate contract mismatch")
        self.collection_driver = driver

    def _compile(self, function):
        if not self.cfg.compile:
            return function
        if self.device.type == "mps":
            # Inductor Metal codegen is not usable on MPS; keep AOT graph
            # capture without kernel generation.
            return torch.compile(function, backend="aot_eager")
        return torch.compile(function)

    @contextmanager
    def profile_section(self, name):
        """Opt-in synchronized timings, with operator ranges for torch.profiler."""
        if not self.cfg.profile:
            yield
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.profiler.record_function(name):
            yield
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        self.profile_ms.setdefault(name, []).append(1000 * (time.perf_counter() - started))

    def _make_world_model(self) -> WorldModel:
        if self.cfg.test_hidden_dims is not None:
            return WorldModel(
                hidden=self.cfg.test_hidden_dims,
                num_joints=self.mdp.num_joints,
                state_layout=self.state_layout,
                context_dim=self.mdp.context_dim,
                structured=self.cfg.wm_structured,
            )
        return WorldModel(
            hidden=self.cfg.wm_hidden,
            num_joints=self.mdp.num_joints,
            state_layout=self.state_layout,
            context_dim=self.mdp.context_dim,
            structured=self.cfg.wm_structured,
            terrain_dim=self.terrain_dim if self.cfg.terrain_conditioning else 0,
            auxiliary_dims=getattr(self.mdp, "auxiliary_dims", None),
        )

    def _make_policy(self) -> Policy:
        goal_dim = self.mdp.goal_frame_dim * self.cfg.goal_frames
        policy = Policy(
            self.mdp.obs_dim,
            goal_dim,
            hist=self.cfg.hist,
            z_dim=self.cfg.z_dim,
            num_joints=self.mdp.num_joints,
            direct_spec=getattr(self.mdp, "policy_spec", None),
            hidden=self.cfg.policy_hidden,
            goal_mode=self.cfg.goal_mode,
        )
        if self.cfg.test_hidden_dims is not None:
            enc_output = policy.enc[-1]
            assert isinstance(enc_output, nn.Linear)
            z_dim = enc_output.out_features
            policy.enc = mlp(goal_dim, self.cfg.test_hidden_dims, z_dim)
            policy.dec = mlp(
                z_dim + self.mdp.obs_dim * self.cfg.hist,
                self.cfg.test_hidden_dims,
                self.mdp.num_joints,
            )
            dec_output = policy.dec[-1]
            assert isinstance(dec_output, nn.Linear)
            with torch.no_grad():
                dec_output.weight.mul_(0.01)
                dec_output.bias.zero_()
        return policy

    def _state_info(self) -> dict[str, torch.Tensor]:
        state = self.env.state
        if state is None:
            state = self.env.init_state()
        info: dict[str, torch.Tensor] = state.info[SUPERMIMIC_STATE_KEY]
        if self._bridged:
            info = {key: value.to(self.device) for key, value in info.items()}
        return info

    def _critic_input_dim(self) -> int:
        info = self._state_info()
        with torch.no_grad():
            features = self.mdp.critic_features(
                self._unflatten_state(info["s"]),
                info["f"],
                self.mdp.normalize_context(info["xi"]),
            )
        return int(
            features.shape[-1]
            + self.mdp.goal_frame_dim * self.cfg.goal_frames
            + (self.terrain_dim if self.cfg.critic_terrain_conditioning else 0)
        )

    def _unflatten_state(self, value):
        return unflatten_state(value, getattr(self, "state_layout", None))

    def _terrain_scan(self, state):
        if not self.cfg.terrain_conditioning:
            return None
        return self._query_terrain(state, self.cfg.terrain_sensor_grad)

    def _query_terrain(self, state, sensor_grad):
        query = getattr(self.mdp, "terrain_features", None)
        if query is not None:
            return query(state, sensor_grad=sensor_grad)
        return self.mdp.terrain.local_scan(state[0], state[1], sensor_grad=sensor_grad)

    def _wm_step(self, state, action, normalized_context):
        return self.wm.step(state, action, normalized_context, self._terrain_scan(state))

    def _wm_step_aux(self, state, action, normalized_context):
        return self.wm.step_with_auxiliary(state, action, normalized_context, self._terrain_scan(state))

    def _rollout_predictions(self, states, actions, contexts, *, auxiliary=False, mask=None):
        state = self._unflatten_state(states[:, 0])
        predictions, auxiliary_predictions = [], []
        for index in range(actions.shape[1]):
            previous = state
            args = (state, actions[:, index], self.mdp.normalize_context(contexts[:, index]))
            if auxiliary:
                state, heads = self._wm_step_aux(*args)
                auxiliary_predictions.append(heads)
            else:
                state = self._wm_step(*args)
            predictions.append(state)
            if mask is not None:
                # The suffix of a short collision window is padding. Freeze
                # recurrence there so the impact state is not integrated repeatedly.
                active = mask[:, index].bool()
                state = tuple(
                    torch.where(active.reshape(-1, *((1,) * (current.ndim - 1))), current, old)
                    for current, old in zip(state, previous, strict=True)
                )
        return (
            tuple(torch.stack(items, 1) for items in zip(*predictions)),
            {
                name: torch.stack([item[name] for item in auxiliary_predictions], 1)
                for name in (auxiliary_predictions[0] if auxiliary_predictions else ())
            },
        )

    def _wm_rollout(self, states, actions, contexts):
        return self._rollout_predictions(states, actions, contexts)[0]

    def _wm_err(
        self, predicted: State, next_states: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        error = (self.wm.state_error(predicted, self._unflatten_state(next_states)) / std) ** 2
        error = error.mean(-1)
        return (error * mask).sum() / next_states.shape[0], error[:, -1]

    def _imag_step(
        self,
        state: State,
        obs_hist: torch.Tensor,
        previous_action: torch.Tensor,
        frames: torch.Tensor,
        context: torch.Tensor,
        normalized_context: torch.Tensor,
        goal: torch.Tensor,
    ) -> tuple[State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action = self.pi(obs_hist, goal)
        if getattr(self, "grounded", False):
            next_state, auxiliary = self._wm_step_aux(state, action, normalized_context)
        else:
            next_state = self._wm_step(state, action, normalized_context)
        next_frames = frames + 1
        obs = self.mdp.add_noise(self.mdp.obs(next_state, action, context, next_frames))
        next_hist = torch.cat((obs_hist[:, 1:], obs.unsqueeze(1)), 1)
        next_goal = (
            goal
            if self.cfg.goal_mode == "direct"
            else self.mdp.goal(next_frames, self.cfg.goal_frames)
        )
        step = (next_state, action, next_hist, next_frames, next_goal)
        return (*step, auxiliary) if getattr(self, "grounded", False) else step

    def _reward_term(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mdp.reward(state, frames, action, previous_action), self.mdp.soft_termination(
            state, frames
        )

    def _critic_input(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        parts = (self.mdp.critic_features(state, frames, normalized_context), goal)
        if self.cfg.critic_terrain_conditioning:
            # Keep pose derivatives for Actor BPTT through the frozen Critic.
            # Query this state's pose, never a scan cached at the rollout start.
            parts += (self._query_terrain(state, True),)
        return torch.cat(parts, -1)

    def _batched_reward_term(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _SAFE_GEOMETRY_BATCH or len(frames) <= _SAFE_GEOMETRY_BATCH:
            reward, done = self._reward_term_fn(state, frames, action, previous_action)
            return reward, done
        reward_parts, done_parts = [], []
        for start in range(0, len(frames), _SAFE_GEOMETRY_BATCH):
            stop = start + _SAFE_GEOMETRY_BATCH
            reward, done = self._reward_term_fn(
                cast(State, tuple(item[start:stop] for item in state)),
                frames[start:stop],
                action[start:stop],
                previous_action[start:stop],
            )
            reward_parts.append(reward)
            done_parts.append(done)
        return torch.cat(reward_parts), torch.cat(done_parts)

    def _batched_critic_input(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        if not _SAFE_GEOMETRY_BATCH or len(frames) <= _SAFE_GEOMETRY_BATCH:
            return self._critic_input_fn(state, frames, normalized_context, goal)
        parts = []
        for start in range(0, len(frames), _SAFE_GEOMETRY_BATCH):
            stop = start + _SAFE_GEOMETRY_BATCH
            parts.append(
                self._critic_input_fn(
                    cast(State, tuple(item[start:stop] for item in state)),
                    frames[start:stop],
                    normalized_context[start:stop],
                    goal[start:stop],
                )
            )
        return torch.cat(parts)

    @torch.no_grad()
    def collect(self, n_steps: int) -> None:
        for _ in range(n_steps):
            info = self._state_info()
            state = self._unflatten_state(info["s"])
            obs = self.mdp.add_noise(self.mdp.obs(state, info["a_prev"], info["xi"], info["f"]))
            fresh = info["ep_step"] == 0
            shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), 1)
            self.obs_hist = torch.where(
                fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted
            )
            goal = (
                info["g"]
                if self.cfg.goal_mode == "direct"
                else self.mdp.goal(info["f"], self.cfg.goal_frames)
            )
            self.pi.obs_norm.update(obs)
            self.pi.goal_norm.update(goal)
            if self.cfg.driver_enabled:
                if self.collection_driver is None:
                    raise ValueError("driver_enabled requires a validated collection driver")
                self.collection_driver.reset(fresh)
                action = self.collection_driver(self.obs_hist, goal)
                if action.shape != info["a_prev"].shape or not torch.isfinite(action).all():
                    raise ValueError("Driver returned invalid action")
            else:
                action = self.pi(self.obs_hist, goal)
            bound = 1 if self.cfg.goal_mode == "direct" else 20
            collection = getattr(self.env, "reference_collection", None)
            if collection is not None:
                term = self.env.command_manager.get_term("velocity")
                mixed = self.env.action_manager.get_term("mixed")
                with self.profile_section("reference_collection"):
                    action, mixed.reference_mask = collection.action(
                        action.to(self.env_device), term, mixed
                    )
            if self.cfg.goal_mode == "direct" and hasattr(self.env, "set_collection_exploration"):
                self.env.set_collection_exploration(self.cfg.action_noise)
                action = action.clamp(-bound, bound)
            else:
                action = torch.clamp(
                    action + self.cfg.action_noise * torch.randn_like(action), -bound, bound
                )
            with self.profile_section("simulation"):
                if self._bridged:
                    step_state = self.env.step(action.to(self.env_device))
                else:
                    step_state = self.env.step(action)
            transition = step_state.info[SUPERMIMIC_TRANSITION_KEY]
            if collection is not None:
                collection.observe(
                    transition,
                    self.env.velocity_next_state,
                    self.env.termination_manager.get_term("fallen"),
                )
                strict_success = self.env.termination_manager.get_term("traversal_finished")
                transition = {**transition, "traversal_success": strict_success.clone()}
            completed_skills = (
                transition["actor_skill_success"].nonzero().flatten()
                if collection is not None
                else None
            )
            if self._bridged:
                transition = {key: value.to(self.device) for key, value in transition.items()}
            if self.cfg.terrain_training:
                self.buffer.mark_reset_boundary(transition["ep_step"] == 0)
            self.buffer.add(transition, completed_skills=completed_skills)
            initial = self._unflatten_state(transition["s"])
            next_state = self._unflatten_state(transition["s1"])
            self.wm.in_norm.update(
                self.wm.inputs(
                    initial,
                    transition["a"],
                    self.mdp.normalize_context(transition["xi"]),
                    self._terrain_scan(initial),
                )
            )
            target = self.wm.targets(initial, next_state)
            self.wm.out_norm.update(target)
            if self.cfg.wm_structured:
                self.wm.inc_norm.update(self.wm.increments(initial, next_state))
            else:
                self.wm.inc_norm.update(target)
            self.sim_steps += self.env.num_envs
            self.stats["r"].append(transition["r"].mean() / self.mdp.max_step_reward)
            self.stats["term"].append(transition["term"].float().sum())
            self.stats["done"].append(transition["done"].float().sum())
            if "ep_len" in transition:
                self.stats["ep_len"].append(transition["ep_len"].mean())
                self.stats["ep_ret"].append(transition["ep_ret_norm"].mean())

    def wm_update(self) -> tuple[torch.Tensor, torch.Tensor]:
        timing = self.profile_section("wm_fit")
        timing.__enter__()
        with self.profile_section("replay_sampling"):
            window = self.buffer.sample_windows(self.cfg.wm_batch, self.cfg.wm_window)
        if getattr(self, "grounded", False):
            predicted, auxiliary = self._rollout_predictions(
                window["s"], window["a"], window["xi"], auxiliary=True,
                mask=window["mask"] if self.buffer.severe_history is not None else None,
            )
        else:
            predicted = self._wm_rollout_fn(window["s"], window["a"], window["xi"])
        loss, last_error = self._wm_err_fn(predicted, window["s1"], window["mask"])
        if getattr(self, "grounded", False):
            from unisupermimic.tasks.velocity.go2w.tgi_logging import wm_auxiliary_loss, wm_metrics

            record = (self.iteration + 1) % self.cfg.log_every == 0
            aux_loss, aux_metrics = wm_auxiliary_loss(auxiliary, window, self.mdp.grounding, metrics=record)
            loss = loss + aux_loss * self.cfg.wm_window
            if record:
                self.extra_state["tgi_wm"] = aux_metrics | wm_metrics(
                    predicted, self._unflatten_state(window["s1"]), window["mask"]
                )
                self.extra_state["tgi_wm"].update(
                    dynamics_multi_step=(loss.detach() / self.cfg.wm_window - aux_loss.detach()),
                    dynamics_single_step=self._wm_err(
                        tuple(value[:, :1] for value in predicted), window["s1"][:, :1], window["mask"][:, :1]
                    )[0].detach(),
                )
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.wm.parameters(), 1.0, error_if_nonfinite=self.cfg.strict_finite
        )
        self.opt_wm.step()
        self.update_counts["wm"] += 1
        if self.buffer.history is not None:
            split = self.buffer.last_history_split
            with torch.no_grad():
                std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
                per_window = (
                    (
                        self.wm.state_error(
                            tuple(v.detach() for v in predicted),
                            self._unflatten_state(window["s1"]),
                        )
                        / std
                    )
                    ** 2
                ).mean(-1)
                per_window = (per_window * window["mask"]).sum(-1) / self.cfg.wm_window
                self.extra_state["wm_recent_loss"] = (
                    float(per_window[:split].mean()) if split else None
                )
                self.extra_state["wm_historical_loss"] = (
                    float(per_window[split:].mean()) if split < len(per_window) else None
                )
            self.extra_state["wm_recent_error8"] = (
                float(last_error[:split].detach().mean()) if split else None
            )
            self.extra_state["wm_historical_error8"] = (
                float(last_error[split:].detach().mean()) if split < len(last_error) else None
            )
        if self.motion_prior is not None and self.update_counts["wm"] % self.cfg.wm_batches == 0:
            with torch.no_grad():
                h1 = self.wm.state_error(
                    tuple(v[:, 0].detach() for v in predicted),
                    self._unflatten_state(window["s1"][:, 0]),
                )
                self.extra_state["wm_h1_state_rmse"] = h1.square().mean().sqrt()
                self.extra_state["wm_h8_state_rmse"] = (
                    self.wm.state_error(
                        tuple(v[:, -1].detach() for v in predicted),
                        self._unflatten_state(window["s1"][:, -1]),
                    )
                    .square()
                    .mean()
                    .sqrt()
                )
        mask = window["mask"][:, -1]
        mean_last_error = (last_error.detach() * mask).sum() / mask.sum().clamp(min=1)
        timing.__exit__(None, None, None)
        return loss.detach() / self.cfg.wm_window, mean_last_error

    def _sample_valid_starts(
        self, batch_size: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if getattr(self, "grounded", False):
            def valid_frames(frames):
                return self.mdp.valid_imagination_start(frames, self.cfg.horizon)

            old = None
            historical = int(batch_size * self.cfg.successful_actor_fraction)
            if historical and self.buffer.history is not None and self.buffer.history.size:
                old = self.buffer.successful_actor_starts(historical, self.cfg.hist, valid_frames)
            historical = 0 if old is None else len(old[0]["s"])
            weights = self.actor_domain_weights
            if weights is None:
                weights = [1.0] * self.buffer.domain_count
            live = self.buffer.sample_starts(
                batch_size - historical, self.cfg.hist, self.cfg.command_start_weights,
                weights, valid_frames,
            )
            self.extra_state["tgi_actor_historical_fraction"] = historical / batch_size
            if old is None:
                return live
            return tuple(
                {key: torch.cat((part[key], past[key]), 0) for key in part}
                for part, past in zip(live, old)
            )
        if self.actor_domain_weights is not None:
            # Validate frames BEFORE domain allocation; oversampling then truncating
            # would destroy the requested domain ratios.
            return self.buffer.sample_starts(
                batch_size,
                self.cfg.hist,
                self.cfg.command_start_weights,
                self.actor_domain_weights,
                lambda frames: self.mdp.valid_imagination_start(frames, self.cfg.horizon),
            )
        if self.cfg.no_sync:
            # Fixed-size selection without reading the valid count on the host: oversample by 2x,
            # stable-sort the valid starts first, and keep the leading ``batch_size``. Only starts
            # within ``horizon`` frames of a clip end are invalid (< 1 %), so 2x is enough.
            start, history = self.buffer.sample_starts(
                2 * batch_size, self.cfg.hist, self.cfg.command_start_weights
            )
            valid = self.mdp.valid_imagination_start(start["f"], self.cfg.horizon)
            indices = torch.sort((~valid).to(torch.uint8), stable=True).indices[:batch_size]
            return (
                {key: value[indices] for key, value in start.items()},
                {key: value[indices] for key, value in history.items()},
            )

        starts = []
        histories = []
        count = 0
        while count < batch_size:
            start, history = self.buffer.sample_starts(
                2 * batch_size, self.cfg.hist, self.cfg.command_start_weights
            )
            valid = self.mdp.valid_imagination_start(start["f"], self.cfg.horizon)
            indices = valid.nonzero(as_tuple=False).squeeze(-1)[: batch_size - count]
            starts.append({key: value[indices] for key, value in start.items()})
            histories.append({key: value[indices] for key, value in history.items()})
            count += len(indices)

        def concatenate(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}

        return concatenate(starts), concatenate(histories)

    def policy_update(
        self,
        update_actor: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        start, history = self._sample_valid_starts(self.cfg.pi_batch)
        if "command_mode" in start:
            self.extra_state.setdefault(
                "actual_policy_start_modes", torch.zeros(6, device=self.device, dtype=torch.long)
            ).add_(torch.bincount(start["command_mode"], minlength=6))
            if update_actor:
                self.extra_state.setdefault(
                    "actual_actor_start_modes", torch.zeros(6, device=self.device, dtype=torch.long)
                ).add_(torch.bincount(start["command_mode"], minlength=6))
                if "terrain_level" in start:
                    scope_levels = (
                        self.env.command_manager.get_term("velocity").cfg.terrain_max_level + 1
                    )
                    self.extra_state.setdefault(
                        "actual_actor_start_scopes",
                        torch.zeros(
                            self.buffer.domain_count,
                            scope_levels,
                            device=self.device,
                            dtype=torch.long,
                        ),
                    ).view(-1).add_(
                        torch.bincount(
                            start["command_domain"] * scope_levels + start["terrain_level"],
                            minlength=self.buffer.domain_count * scope_levels,
                        )
                    )
        if update_actor and "collection_source" in start:
            from unisupermimic.tasks.velocity.go2w.motion_prior import (
                command_keys,
                command_speed_bins,
            )

            _, signed = command_keys(start["g"][:, :3])
            self.extra_state["actor_start_distribution"] = torch.bincount(
                (start["collection_source"].long() * 27 + signed) * 3
                + command_speed_bins(start["g"][:, :3]),
                minlength=4 * 27 * 3,
            ).view(4, 27, 3)
        if update_actor and "command_speed_level" in start and "collection_source" not in start:
            levels = self.env.command_manager.get_term("velocity").cfg.terrain_max_level + 1
            # Last speed slot is explicitly UNKNOWN for replay predating metadata.
            speed = torch.where(start["command_speed_level"] < 0, 4, start["command_speed_level"])
            self.extra_state.setdefault(
                "actor_starts_domain_terrain_speed",
                torch.zeros(
                    self.buffer.domain_count, levels, 5, device=self.device, dtype=torch.long
                ),
            ).view(-1).add_(
                torch.bincount(
                    (start["command_domain"] * levels + start["terrain_level"]) * 5 + speed,
                    minlength=self.buffer.domain_count * levels * 5,
                )
            )
        state = self._unflatten_state(start["s"])
        context, frames, previous_action = start["xi"], start["f"], start["a_prev"]
        normalized_context = self.mdp.normalize_context(context)
        with torch.no_grad():
            obs_hist = self.mdp.obs(
                self._unflatten_state(history["s"]),
                history["a_prev"],
                history["xi"],
                history["f"],
            )
        obs_hist = self.mdp.add_noise(obs_hist)
        _set_requires_grad(self.wm, False)
        _set_requires_grad(self.critic, False)

        batch_size = self.cfg.pi_batch
        initial_goal = (
            start["g"]
            if self.cfg.goal_mode == "direct"
            else self.mdp.goal(frames, self.cfg.goal_frames)
        )
        goal = initial_goal
        initial_state = state
        matched = None
        if update_actor and self.motion_prior is not None and self.motion_prior_weight:
            with self.profile_section("reference_matching"):
                matched = self.motion_prior.match(
                    state,
                    initial_goal[:, :3],
                    start["command_domain"] == 0,
                    start.get("reference_clip"),
                    torch.where(start["collection_source"] == 2, start["reference_phase"], -1)
                    if "collection_source" in start
                    else None,
                )
        states, actions, previous_actions, all_frames, goals = [], [], [], [], []
        collisions = []
        actor_timing = self.profile_section("actor_bptt")
        actor_timing.__enter__()
        try:
            for _ in range(self.cfg.horizon):
                previous_actions.append(previous_action)
                step = self._imag_step_fn(
                    state,
                    obs_hist,
                    previous_action,
                    frames,
                    context,
                    normalized_context,
                    goal,
                )
                state, previous_action, obs_hist, frames, goal = step[:5]
                if getattr(self, "grounded", False):
                    logits = step[5].get("nonwheel_collision")
                    probability = logits.sigmoid() if logits is not None else state[0].new_zeros((batch_size, 2))
                    collisions.append(probability)
                states.append(state)
                actions.append(previous_action)
                all_frames.append(frames)
                goals.append(goal)

            def flatten(parts: list[torch.Tensor]) -> torch.Tensor:
                return torch.stack(parts).flatten(0, 1)

            all_states = cast(
                State, tuple(flatten([item[index] for item in states]) for index in range(6))
            )
            flat_frames = flatten(all_frames)
            if self.cfg.goal_mode == "direct":
                # Commands are sampled from immutable replay values and held over the
                # entire imagined rollout. Acceleration uses the preceding state.
                predecessors = [initial_state, *states[:-1]]
                previous_states = cast(
                    State, tuple(flatten([item[i] for item in predecessors]) for i in range(6))
                )
                reward_kwargs = {}
                if getattr(self, "grounded", False):
                    collision = flatten(collisions)
                    reward_kwargs["collision"] = collision[:, 0] * (1 - collision[:, 1])
                    reward_kwargs["severe_collision"] = collision[:, 1]
                rewards = self.mdp.reward_transition(
                    previous_states,
                    all_states,
                    flatten(goals),
                    flatten(actions),
                    flatten(previous_actions),
                    **reward_kwargs,
                    **(
                        self.mdp.imagination_reward_kwargs(start, self.cfg.horizon)
                        if hasattr(self.mdp, "imagination_reward_kwargs")
                        else {}
                    ),
                )
                dones = self.mdp.soft_termination(all_states, flat_frames)
                if getattr(self, "grounded", False):
                    # Fall and collision overlap on the same physical transition.
                    dones = torch.maximum(dones, collision[:, 1])
                    boundary = self.mdp.imagination_boundary(all_states[0], start, self.cfg.horizon)
                    dones = torch.where(boundary, 1.0, dones)
            else:
                rewards, dones = self._batched_reward_term(
                    all_states, flat_frames, flatten(actions), flatten(previous_actions)
                )
            rewards = rewards.view(self.cfg.horizon, batch_size)
            dones = dones.view(self.cfg.horizon, batch_size)
            # The Actor should not improve its objective by increasing a modeled
            # termination probability to avoid negative future return. Keep the
            # survival weights in the forward pass and learn hazards via reward.
            survival_dones = dones.detach() if self.grounded else dones
            alive = torch.cumprod(1 - survival_dones, 0)
            continuation = torch.cat((torch.ones(1, batch_size, device=self.device), alive[:-1]), 0)
            discount = self.cfg.gamma ** torch.arange(
                self.cfg.horizon, device=self.device, dtype=torch.float32
            ).unsqueeze(-1)
            objective = (discount * continuation * rewards).sum(0)
            reward_loss = -objective.mean()
            critic_loss = objective.new_zeros(())
            survival = alive[-1]
            reward_sum = (continuation * rewards).detach().sum(0)
            detached_rewards, detached_dones = rewards.detach(), dones.detach()
            if not self.cfg.no_critic:
                bootstrap = self.critic(
                    self._critic_input_fn(state, frames, normalized_context, goal)
                )
                critic_loss = (
                    -(self.cfg.gamma**self.cfg.horizon)
                    * (survival * (bootstrap * self._v_std + self._v_mean)).mean()
                )
            loss = reward_loss + critic_loss
            if matched is not None:
                with self.profile_section("prior_loss"):
                    joint_states = (
                        None,
                        None,
                        None,
                        None,
                        torch.stack([t[4] for t in states], dim=1),
                        torch.stack([t[5] for t in states], dim=1),
                    )
                    prior, prior_stats = self.motion_prior.loss(joint_states, matched, alive)
                    weighted = self.motion_prior_weight * prior
                    prior_stats.update(
                        loss=prior.detach(),
                        weighted_loss=weighted.detach(),
                        rl_objective=-loss.detach(),
                        weight=self.motion_prior_weight,
                        **self.motion_prior.match_metrics,
                    )
                    interval = self.motion_prior_diagnostics
                    if interval and (self.update_counts["actor"] % interval == 0):
                        parameters = tuple(self.pi.parameters())
                        gradients = []
                        for component in (reward_loss, critic_loss, weighted):
                            flat = (
                                torch.cat(
                                    [
                                        g.flatten()
                                        for g in torch.autograd.grad(
                                            component, parameters, retain_graph=True
                                        )
                                    ]
                                )
                                if component.requires_grad
                                else None
                            )
                            gradients.append(flat)
                        reward_grad, critic_grad, prior_grad = gradients
                        if critic_grad is None:
                            critic_grad = torch.zeros_like(reward_grad)
                        reward_norm, critic_norm, prior_norm = [
                            v.norm() for v in (reward_grad, critic_grad, prior_grad)
                        ]
                        task_norm = (reward_grad + critic_grad).norm()
                        prior_stats.update(
                            reward_gradient_norm=reward_norm,
                            rl_gradient_norm=task_norm,
                            critic_gradient_norm=critic_norm,
                            prior_gradient_norm=prior_norm,
                            prior_to_reward_gradient_ratio=prior_norm
                            / reward_norm.clamp_min(1e-12),
                            prior_to_task_gradient_ratio=prior_norm / task_norm.clamp_min(1e-12),
                            critic_to_reward_gradient_ratio=critic_norm
                            / reward_norm.clamp_min(1e-12),
                            cosine_reward_prior=F.cosine_similarity(reward_grad, prior_grad, dim=0),
                            cosine_critic_prior=F.cosine_similarity(critic_grad, prior_grad, dim=0),
                            cosine_reward_critic=F.cosine_similarity(
                                reward_grad, critic_grad, dim=0
                            ),
                        )
                        _, _, _, _, usable, _, _, _ = matched
                        command = initial_goal[:, :3]
                        for axis, name in ((1, "lateral"), (2, "yaw")):
                            single_axis = (command != 0).sum(-1) == 1
                            for sign, direction in ((1, "positive"), (-1, "negative")):
                                subset = usable & single_axis & (sign * command[:, axis] > 0)
                                if not subset.any():
                                    continue
                                q, qd, wheels, weights, _, distance, candidate, categories = matched
                                directed_match = (
                                    q,
                                    qd,
                                    wheels,
                                    weights * subset,
                                    subset,
                                    distance,
                                    candidate,
                                    categories,
                                )
                                directed_loss, _ = self.motion_prior.loss(
                                    joint_states, directed_match, alive
                                )
                                directed_grad = torch.autograd.grad(
                                    self.motion_prior_weight * directed_loss,
                                    parameters,
                                    retain_graph=True,
                                )
                                prior_stats[f"prior_gradient_norm_{name}_{direction}"] = torch.cat(
                                    [gradient.flatten() for gradient in directed_grad]
                                ).norm()
                        prior_stats["actor_saturation_fraction"] = (
                            (flatten(actions).detach().abs() >= 0.98).float().mean()
                        )
                        self.extra_state["motion_prior_gradient_metrics"] = prior_stats.copy()
                    if self.iteration % self.cfg.log_every == 0:
                        with torch.no_grad():
                            from .geometry import matvec

                            rotation = all_states[1].transpose(-1, -2)
                            prediction = torch.cat(
                                (
                                    matvec(rotation, all_states[2])[..., :2],
                                    matvec(rotation, all_states[3])[..., 2:3],
                                ),
                                -1,
                            )
                            delta = (
                                (prediction - flatten(goals)[..., :3])
                                .square()
                                .view(self.cfg.horizon, batch_size, 3)
                            )
                            prior_stats["imagined_tracking_rmse"] = (
                                (delta * continuation[..., None]).sum((0, 1))
                                / continuation.sum().clamp_min(1)
                            ).sqrt()
                    self.extra_state["motion_prior_metrics"] = prior_stats
                    loss = loss + weighted
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
            nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
            if self.cfg.strict_finite and not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite actor gradient; optimizer not stepped")
            if not update_actor:
                pass  # Critic warmup must not mutate actor Adam moments or weights.
            elif self.cfg.no_sync:
                # Skip a non-finite update without reading the norm on the host: zero the
                # gradients on-device instead of branching on ``torch.isfinite``.
                finite = torch.isfinite(grad_norm)
                for parameter in self.pi.parameters():
                    if parameter.grad is not None:
                        parameter.grad.copy_(torch.where(finite, parameter.grad, 0.0))
                self.opt_pi.step()
            elif torch.isfinite(grad_norm):
                self.opt_pi.step()
            if update_actor:
                self.update_counts["actor"] += 1
            if update_actor and self.pi_avg is not None:
                self.pi_avg.update_parameters(self.pi)
        finally:
            _set_requires_grad(self.wm, True)
            _set_requires_grad(self.critic, True)
            actor_timing.__exit__(None, None, None)

        critic_timing = self.profile_section("critic_update")
        critic_timing.__enter__()
        value_loss = torch.zeros((), device=self.device)
        if not self.cfg.no_critic:
            with torch.no_grad():
                critic_states = cast(
                    State,
                    tuple(
                        torch.cat(
                            (
                                initial_state[index].unsqueeze(0),
                                torch.stack([item[index].detach() for item in states]),
                            ),
                            0,
                        ).flatten(0, 1)
                        for index in range(6)
                    ),
                )
                critic_frames = torch.cat(
                    (start["f"].unsqueeze(0), torch.stack(all_frames)), 0
                ).flatten()
                critic_goals = torch.cat(
                    (initial_goal.unsqueeze(0), torch.stack(goals)), 0
                ).flatten(0, 1)
                critic_context = (
                    normalized_context.unsqueeze(0)
                    .expand(self.cfg.horizon + 1, -1, -1)
                    .flatten(0, 1)
                )
                critic_input = self._batched_critic_input(
                    critic_states, critic_frames, critic_context, critic_goals
                ).view(self.cfg.horizon + 1, batch_size, -1)
            self.critic.norm.update(critic_input)
            with torch.no_grad():
                values = self.critic(critic_input) * self._v_std + self._v_mean
                target = values[-1]
                targets = []
                for index in range(self.cfg.horizon - 1, -1, -1):
                    target = detached_rewards[index] + self.cfg.gamma * (
                        1 - detached_dones[index]
                    ) * ((1 - self.cfg.lam) * values[index + 1] + self.cfg.lam * target)
                    targets.append(target)
                targets = torch.stack(targets[::-1])
                target_mean = targets.mean()
                target_std = targets.std().clamp(min=1e-2)
                if not self._v_init:
                    self._v_mean = target_mean.detach()
                    self._v_std = target_std.detach()
                    self._v_init = True
                else:
                    self._v_mean = (1 - self._v_ema) * self._v_mean + self._v_ema * target_mean
                    self._v_std = (
                        ((1 - self._v_ema) * self._v_std**2 + self._v_ema * target_std**2)
                        .sqrt()
                        .clamp(min=1e-2)
                    )
                targets = ((targets - self._v_mean) / self._v_std).clamp(-20.0, 20.0)
            flat_input = critic_input[:-1].reshape(-1, critic_input.shape[-1])
            flat_targets = targets.reshape(-1)
            num_samples = flat_input.shape[0]
            minibatch_size = num_samples // self.cfg.critic_minibatches
            if minibatch_size == 0:
                raise ValueError("critic_minibatches exceeds the number of imagined transitions")
            for _ in range(self.cfg.critic_epochs):
                permutation = torch.randperm(num_samples, device=self.device)
                for index in range(self.cfg.critic_minibatches):
                    indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
                    value_loss = (
                        (self.critic(flat_input[indices]) - flat_targets[indices]) ** 2
                    ).mean()
                    self.opt_v.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.critic.parameters(), 1.0, error_if_nonfinite=self.cfg.strict_finite
                    )
                    self.opt_v.step()
                    self.update_counts["critic"] += 1

        imagined_reward = (reward_sum / self.cfg.horizon / self.mdp.max_step_reward).mean()
        critic_timing.__exit__(None, None, None)
        return (
            loss.detach(),
            value_loss.detach(),
            imagined_reward,
            grad_norm.detach(),
            survival.mean().detach(),
        )

    def lr_at(self, iteration: int) -> float:
        if iteration >= self.cfg.lr_decay_iters:
            return self.cfg.lr * 0.03
        return self.cfg.lr * (
            0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * iteration / self.cfg.lr_decay_iters))
        )

    def actor_scale_at(self, iteration: int) -> float:
        start = self.cfg.wm_only_iters + self.cfg.critic_warmup_iters
        if iteration < start:
            return 0.0
        ramp = min(1.0, (iteration - start + 1) / max(1, self.cfg.actor_ramp_iters))
        return self.cfg.actor_lr_scale * ramp

    def set_learning_rates(self, iteration: int) -> float:
        rate = self.lr_at(iteration)
        for optimizer, scale in (
            (self.opt_wm, self.cfg.wm_lr_scale),
            (self.opt_v, 1.0),
            (self.opt_pi, self.actor_scale_at(iteration)),
        ):
            for group in optimizer.param_groups:
                group["lr"] = rate * scale
        return rate

    def _checkpoint(self, include_optimizers: bool) -> dict[str, Any]:
        policy_state = (
            self.pi_avg.module.state_dict() if self.pi_avg is not None else self.pi.state_dict()
        )
        checkpoint = {
            "wm": self.wm.state_dict(),
            "pi": policy_state,
            "iteration": self.iteration,
            "wall_time": self.wall_time,
            "sim_steps": self.sim_steps,
            "args": asdict(self.cfg),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.cfg.goal_mode == "direct":
            checkpoint["task_contract"] = self.env.supermimic_contract
        if hasattr(self.env, "tgi_env_overrides"):
            checkpoint["env_overrides"] = self.env.tgi_env_overrides
        if self.pi_avg is not None:
            checkpoint["pi_live"] = self.pi.state_dict()
        if include_optimizers:
            checkpoint.update(
                {
                    "critic": self.critic.state_dict(),
                    "opt_wm": self.opt_wm.state_dict(),
                    "opt_pi": self.opt_pi.state_dict(),
                    "opt_v": self.opt_v.state_dict(),
                }
            )
        if self.cfg.checkpoint_replay:
            checkpoint.update(
                extra_state=self.extra_state,
                update_counts=self.update_counts.copy(),
                step_accumulator=self.step_accumulator,
                value_normalization={
                    "mean": self._v_mean,
                    "std": self._v_std,
                    "initialized": self._v_init,
                },
                resume_semantics="weights_optimizers_replay_curriculum; fresh_environment; not_step_equivalent",
            )
        collection = getattr(self.env, "reference_collection", None)
        if collection is not None:
            checkpoint["motion_prior"] = {
                "bank_identity": collection.bank.identity,
                "configuration": collection.cfg,
            }
            if include_optimizers:
                self.extra_state["reference_collection"] = {
                    "identity": collection.bank.identity,
                    "rng": collection.rng.get_state(),
                    "skill_streak": collection.streak.clone(),
                }
                self.extra_state["training_stage"] = collection.stage.state_dict()
        if include_optimizers and self.cfg.checkpoint_replay:
            checkpoint["replay"] = self.buffer.state_dict()
            checkpoint["torch_rng"] = torch.get_rng_state()
            if self.device.type == "cuda":
                checkpoint["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            command = getattr(self.env, "command_manager", None)
            curriculum = command.get_term("velocity").curriculum if command else None
            if curriculum is not None:
                checkpoint["curriculum"] = curriculum.state_dict()
            term = command.get_term("velocity") if command else None
            if getattr(term, "sampler", None) is not None:
                checkpoint["command_sampler"] = term.sampler.state_dict()
                if hasattr(term, "command_counter"):
                    checkpoint["command_counter"] = term.command_counter.clone()
        return checkpoint

    def save(self, path: str | Path | None = None, include_optimizers: bool = True) -> Path:
        destination = Path(path) if path is not None else self.log_dir / "last.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(self._checkpoint(include_optimizers), temporary)
        os.replace(temporary, destination)
        return destination

    def load(self, path: str | Path, *, allow_command_distribution_change=False) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        required = {"critic", "opt_wm", "opt_pi", "opt_v"}
        missing = sorted(required - checkpoint.keys())
        if missing:
            raise ValueError(
                f"SuperMimic resume requires a full last.pt checkpoint; missing {missing} in {path}"
            )
        checkpoint_args = checkpoint.get("args", {})
        validate_resume = getattr(self.mdp, "validate_resume_config", None)
        if validate_resume is not None:
            validate_resume(checkpoint_args, self.cfg)
        if checkpoint_args.get("goal_mode", "encoded") != self.cfg.goal_mode:
            raise ValueError("Cannot resume with a different goal_mode")
        collection = getattr(self.env, "reference_collection", None)
        if collection is not None and checkpoint.get("motion_prior") != {
            "bank_identity": collection.bank.identity,
            "configuration": collection.cfg,
        }:
            raise ValueError("Motion prior configuration or bank differs on resume")
        if self.cfg.goal_mode == "direct":
            old_contract = checkpoint.get("task_contract")
            new_contract = getattr(self.env, "supermimic_contract", None)
            if allow_command_distribution_change:
                from unisupermimic.tasks.velocity.go2.command_sampler import (
                    validate_distribution_migration,
                )

                validator = getattr(
                    self.env, "validate_distribution_migration", validate_distribution_migration
                )
                validator(old_contract, new_contract)
            elif old_contract != new_contract:
                raise ValueError(
                    "Cannot resume Go2 with changed state/action/reward/model/terrain semantics"
                )
            if self.grounded and (
                tuple(checkpoint_args.get("contact_sampling", ())) != tuple(self.cfg.contact_sampling)
                or checkpoint_args.get("severe_archive_capacity", 0) != self.cfg.severe_archive_capacity
            ):
                raise ValueError("Cannot resume TGI with different collision Replay settings")
            for key in (
                "hist",
                "goal_frames",
                "policy_hidden",
                "wm_hidden",
                "wm_structured",
                "action_noise",
            ):
                if checkpoint_args.get(key) != asdict(self.cfg)[key]:
                    raise ValueError(f"Cannot resume with changed {key}")
        for key, default in (
            ("terrain_training", False),
            ("terrain_conditioning", False),
            ("terrain_sensor_grad", True),
            ("critic_terrain_conditioning", False),
        ):
            if checkpoint_args.get(key, default) != getattr(self.cfg, key):
                raise ValueError(f"Cannot resume with changed {key}")
        checkpoint_structured = bool(checkpoint_args.get("wm_structured", False))
        if checkpoint_structured != self.cfg.wm_structured:
            raise ValueError(
                "Cannot resume with a different algo.wm_structured setting "
                f"(checkpoint={checkpoint_structured}, requested={self.cfg.wm_structured})"
            )
        self.wm.load_state_dict(checkpoint["wm"])
        if "pi_live" in checkpoint:
            self.pi.load_state_dict(checkpoint["pi_live"])
        else:
            self.pi.load_state_dict(checkpoint["pi"])
        if self.pi_avg is not None:
            self.pi_avg.module.load_state_dict(checkpoint["pi"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.opt_wm.load_state_dict(checkpoint["opt_wm"])
        self.opt_pi.load_state_dict(checkpoint["opt_pi"])
        self.opt_v.load_state_dict(checkpoint["opt_v"])
        self.iteration = checkpoint["iteration"]
        self.wall_time = checkpoint["wall_time"]
        self.sim_steps = checkpoint["sim_steps"]

        def restore_device(value):
            if isinstance(value, torch.Tensor):
                return value.to(self.device)
            if isinstance(value, dict):
                return {k: restore_device(v) for k, v in value.items()}
            if isinstance(value, list):
                return [restore_device(v) for v in value]
            return value

        self.extra_state = restore_device(checkpoint.get("extra_state", {}))
        self.update_counts = checkpoint.get("update_counts", {"wm": 0, "actor": 0, "critic": 0})
        self.step_accumulator = checkpoint.get("step_accumulator", 0.0)
        if "value_normalization" in checkpoint:
            values = checkpoint["value_normalization"]
            self._v_mean, self._v_std, self._v_init = (
                values["mean"].to(self.device),
                values["std"].to(self.device),
                values["initialized"],
            )
        if "replay" in checkpoint:
            recorded_command_metadata = "command_mode" in checkpoint["replay"]["data"]
            self.buffer.load_state_dict(
                checkpoint["replay"], infer_command_metadata=allow_command_distribution_change
            )
            # Physics and command-manager RNG are deliberately restarted. Close every
            # prior trajectory and clear partial curriculum episodes before new reset.
            self.buffer.mark_reset_boundary(
                torch.ones(self.env.num_envs, device=self.device, dtype=torch.bool)
            )
            command = getattr(self.env, "command_manager", None)
            curriculum = command.get_term("velocity").curriculum if command else None
            if curriculum is not None and "curriculum" in checkpoint:
                curriculum.load_state_dict(checkpoint["curriculum"])
                curriculum.steps.zero_()
                curriculum.episode_fall.zero_()
            term = command.get_term("velocity") if command else None
            if getattr(term, "sampler", None) is not None and "command_sampler" in checkpoint:
                term.sampler.load_state_dict(
                    checkpoint["command_sampler"],
                    allow_distribution_change=allow_command_distribution_change,
                )
            if term is not None and "command_counter" in checkpoint:
                term.command_counter.copy_(checkpoint["command_counter"])
            collection = getattr(self.env, "reference_collection", None)
            if collection is not None:
                saved_collection = self.extra_state["reference_collection"]
                if saved_collection["identity"] != collection.bank.identity:
                    raise ValueError("Motion Bank identity differs on resume")
                collection.rng.set_state(saved_collection["rng"].cpu())
                if "skill_streak" in saved_collection:
                    collection.streak.copy_(saved_collection["skill_streak"])
                collection.stage.restore(self.extra_state["training_stage"])
            self.env.reset()
            self.obs_hist.zero_()
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if self.device.type == "cuda" and "cuda_rng" in checkpoint:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), self.device)
            self.resume_mode = (
                "weights_optimizers_replay_curriculum_restored; environment_resampled; not_exact"
            )
            if allow_command_distribution_change:
                self.extra_state["command_distribution_migration"] = {
                    "source": str(path),
                    "iteration": self.iteration,
                    "old_commands": old_contract["commands"],
                    "new_commands": new_contract["commands"],
                    "old_replay_tags": (
                        "preserved_recorded_command_metadata"
                        if recorded_command_metadata
                        else "inferred_from_recorded_goal_and_tile; not_original_mode_labels"
                    ),
                }
                self.resume_mode += "; explicit_command_distribution_migration"
        else:
            self.resume_mode = (
                "weights_optimizers_only; replay_environment_curriculum_resampled; not_exact"
            )

    @staticmethod
    def _mean(values: list[torch.Tensor]) -> float:
        return float(sum(float(value) for value in values) / max(len(values), 1))

    def train(self, resume: str | Path | None = None) -> dict[str, float | int | bool]:
        if resume is not None:
            self.load(resume)
        start_iteration = self.iteration
        self.stats = _empty_stats()
        logger = SuperMimicLogger(
            env_name=type(self.env).__name__,
            backend=self.backend,
            max_iterations=self.cfg.iterations,
            wm_only_iters=self.cfg.wm_only_iters,
            start_iteration=start_iteration,
            num_envs=self.env.num_envs,
            log_dir=str(self.log_dir),
            log_backend=self.cfg.log_backend,
        )
        logger.start(status="Warming up...")
        try:
            if hasattr(self.env, "prepare_supermimic_iteration"):
                self.env.prepare_supermimic_iteration(self)
            if start_iteration == 0:
                self.collect(self.cfg.warmup_steps)
            required_steps = max(self.cfg.hist, self.cfg.wm_window)
            if start_iteration > 0:
                required_steps = max(required_steps, self.cfg.warmup_steps)
            if self.buffer.size < required_steps:
                self.collect(required_steps - self.buffer.size)
            logger.log_buffer_fill(self.buffer.size, self.cfg.buffer_steps)
            logger.start_training_timer()
            warm_start_steps = self.sim_steps

            log_path = self.log_dir / "train_log.csv"
            with log_path.open("a", encoding="utf-8", newline="") as log_file:
                if log_file.tell() == 0:
                    log_file.write(",".join(_LOG_FIELDS) + "\n")
                log_start = time.time()

                aggregate: dict[str, list[torch.Tensor]] = {
                    key: [] for key in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")
                }
                last_metrics: dict[str, float | int] = {}
                for iteration in range(start_iteration, self.cfg.iterations):
                    if self.cfg.compile and iteration == start_iteration:
                        logger.log_status("Compiling world model (one-off, slow on first run)")
                    if self.cfg.compile and iteration == self.cfg.wm_only_iters:
                        logger.log_status("Compiling policy update (one-off, slow on first run)")
                    if hasattr(self.env, "prepare_supermimic_iteration"):
                        self.env.prepare_supermimic_iteration(self)
                    iteration_start = time.monotonic()
                    learning_rate = self.set_learning_rates(iteration)
                    self.step_accumulator += 1.0 / self.cfg.utd
                    collect_steps = int(self.step_accumulator)
                    self.step_accumulator -= collect_steps
                    stats_mark = len(self.stats["r"])
                    self.collect(collect_steps)
                    train_phase_start = time.monotonic()
                    wm_loss = torch.zeros((), device=self.device)
                    wm_error = torch.zeros((), device=self.device)
                    for _ in range(self.cfg.wm_batches):
                        wm_loss, wm_error = self.wm_update()
                        for name, metric in (("wm_loss", wm_loss), ("wm_err8", wm_error)):
                            if not torch.isfinite(metric).all():
                                raise FloatingPointError(
                                    f"non-finite {name} at iteration {iteration + 1}"
                                )
                    aggregate["wm"].append(wm_loss)
                    aggregate["wm8"].append(wm_error)
                    pi_loss: float | None = None
                    v_loss: float | None = None
                    imag_rew: float | None = None
                    pi_gradnorm: float | None = None
                    imag_survival: float | None = None
                    if iteration >= self.cfg.wm_only_iters:
                        policy_loss, value_loss, imagined_reward, grad_norm, survival = (
                            self.policy_update(update_actor=False)
                            if iteration < self.cfg.wm_only_iters + self.cfg.critic_warmup_iters
                            else self.policy_update()
                        )
                        # Fail fast on divergence instead of checkpointing a diverged model.
                        # ``grad_norm`` is deliberately excluded: ``no_sync`` training already
                        # handles a non-finite gradient by zeroing it and stepping, so a non-finite
                        # gradient is not a divergence signal on its own.
                        for name, metric in (
                            ("pi_loss", policy_loss),
                            ("v_loss", value_loss),
                            ("imag_rew", imagined_reward),
                        ):
                            if not torch.isfinite(metric).all():
                                raise FloatingPointError(
                                    f"non-finite {name} at iteration {iteration + 1}"
                                )
                        aggregate["pi"].append(policy_loss)
                        aggregate["v"].append(value_loss)
                        aggregate["ir"].append(imagined_reward)
                        aggregate["gn"].append(grad_norm)
                        aggregate["surv"].append(survival)
                        pi_loss = float(policy_loss)
                        v_loss = float(value_loss)
                        imag_rew = float(imagined_reward)
                        pi_gradnorm = float(grad_norm)
                        imag_survival = float(survival)
                    train_time = time.monotonic() - train_phase_start
                    self.iteration = iteration + 1
                    iteration_time = time.monotonic() - iteration_start

                    if hasattr(self.env, "finish_supermimic_iteration"):
                        self.env.finish_supermimic_iteration(self)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    self.wall_time += time.monotonic() - iteration_start
                    if self.on_iteration is not None:
                        self.on_iteration(self)
                    iter_rewards = self.stats["r"][stats_mark:]
                    mean_reward = self._mean(iter_rewards) if iter_rewards else None
                    ep_len = self._mean(self.stats["ep_len"]) if self.stats["ep_len"] else None
                    ep_ret_norm = self._mean(self.stats["ep_ret"]) if self.stats["ep_ret"] else None
                    total_done = sum(float(value) for value in self.stats["done"])
                    term_frac = (
                        sum(float(value) for value in self.stats["term"]) / total_done
                        if total_done > 0
                        else None
                    )
                    logger.log_step(
                        self.iteration,
                        wm_loss=float(wm_loss),
                        wm_err8=float(wm_error),
                        pi_loss=pi_loss,
                        v_loss=v_loss,
                        imag_rew=imag_rew,
                        imag_survival=imag_survival,
                        pi_gradnorm=pi_gradnorm,
                        lr=learning_rate,
                        sim_rew=mean_reward,
                        ep_len=ep_len,
                        ep_ret_norm=ep_ret_norm,
                        term_frac=term_frac,
                        iter_sim_steps=collect_steps * self.env.num_envs,
                        collect_time=train_phase_start - iteration_start,
                        learn_time=train_time,
                        iteration_time=iteration_time,
                    )

                    if self.iteration % self.cfg.log_every == 0:
                        iterations_per_second = self.cfg.log_every / (time.time() - log_start)
                        log_start = time.time()
                        row = [
                            self.iteration,
                            self.wall_time / 3600,
                            self.sim_steps,
                            self._mean(aggregate["wm"]),
                            self._mean(aggregate["wm8"]),
                            self._mean(aggregate["pi"]),
                            self._mean(aggregate["v"]),
                            self._mean(aggregate["ir"]),
                            self._mean(aggregate["gn"]),
                            self._mean(aggregate["surv"]),
                            self._mean(self.stats["r"]),
                            ep_len,
                            ep_ret_norm,
                            term_frac,
                            iterations_per_second,
                            learning_rate,
                        ]
                        log_file.write(
                            ",".join(
                                f"{value:.6g}" if isinstance(value, float) else str(value)
                                for value in row
                            )
                            + "\n"
                        )
                        log_file.flush()
                        last_metrics = dict(zip(_LOG_FIELDS, row, strict=True))
                        self.stats = _empty_stats()
                        aggregate = {key: [] for key in aggregate}

                    if (
                        self.iteration % self.cfg.ckpt_every == 0
                        or self.iteration == self.cfg.iterations
                        or self.stop_requested
                    ):
                        with self.profile_section("checkpoint"):
                            self.save()
                        cadence = self.cfg.numbered_ckpt_every
                        if cadence is not None and (
                            cadence == 0
                            or self.iteration % cadence == 0
                            or self.iteration == self.cfg.iterations
                            or self.stop_requested
                        ):
                            numbered = self.save(
                                self.log_dir / f"ckpt_{self.iteration:06d}.pt",
                                include_optimizers=self.cfg.checkpoint_replay,
                            )
                            logger.log_save(str(numbered))
                    if self.stop_requested:
                        break

            logger.finish()
            return {
                **last_metrics,
                "completed": self.iteration >= self.cfg.iterations,
                "iteration": self.iteration,
                "sim_steps": self.sim_steps,
                "timed_sim_steps": self.sim_steps - warm_start_steps,
                "wall_time": self.wall_time,
            }
        finally:
            logger.close()


__all__ = ["SuperMimicConfig", "SuperMimicLearner"]
