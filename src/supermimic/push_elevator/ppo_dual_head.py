"""Training and checkpoint contract for Go2 dual-head PPO."""

import math
import subprocess
import time
from functools import partial

import torch
import yaml

from . import ppo_climbing as climbing
from .button_task import ButtonTask
from .dual_head_ppo import DualHeadActor
from .dual_head_task import LOCO_HEAD, LOCO_TASK, MANI_HEAD, MANI_TASK, DualHeadTask
from .independent_mani import IndependentManiActor
from .loco_only import LocoOnlyTask
from .mani_rsi import BRACE_REWARD_DEFAULTS, GEOMETRY_DIM, GEOMETRY_WIDTHS, ManiRSITask
from .scene import CONFIGS, ROOT
from .unilab.env import read_settings
from .unilab.model import FEET
from .wall_brace import WallBraceTask, configure_wall_brace

SCHEMA = "go2-ppo-dual-head/1"
read_checkpoint = partial(climbing.read_checkpoint, schema=SCHEMA)
ACTOR_GROUPS = [*climbing.GROUPS, "front_regions"]
GROUPS = {
    "actor": ACTOR_GROUPS,
    "critic": [*ACTOR_GROUPS, "privileged", "task_mode", "active_head"],
}


def settings(*, full_mani=False):
    cfg = climbing.settings()
    cfg["ppo"].pop("exploration_rad")
    cfg.update(yaml.safe_load((CONFIGS / "ppo_dual_head.yaml").read_text()))
    # Use the same physical target-rate coefficient across both heads. For
    # Loco this is the existing -0.03 per (0.25 rad)^2 converted to radians.
    cfg["climbing"]["rewards"]["target_rate"] = cfg.pop("target_rate_rad")
    if full_mani:
        cfg.update(yaml.safe_load((CONFIGS / "ppo_dual_head_full_mani.yaml").read_text()))
    return cfg


def configure_mani_rsi(cfg, stage, *, use_rsi=True):
    configure_wall_brace(cfg)
    overrides = yaml.safe_load((CONFIGS / "ppo_mani_rsi.yaml").read_text())
    cfg["head_routing"] = overrides.pop("head_routing")
    cfg["num_envs"] = overrides.pop("num_envs")
    cfg["climbing"]["mani_rsi"] = {**overrides, "stage": stage, "use_rsi": use_rsi}


def configure_independent_mani(cfg, course):
    configure_mani_rsi(cfg, "brace")
    preset = yaml.safe_load((CONFIGS / "ppo_independent_mani.yaml").read_text())
    cfg["ppo"].update(preset["ppo"])
    cfg["exploration"]["mani_initial_std_rad"] = preset["initial_std_rad"]
    cfg["front_foot_ramp_friction"] = preset["front_foot_ramp_friction"]
    cfg["climbing"]["mani_rsi"].update(
        independent_actor=True,
        starting_course=course,
        approach_progress_weight=preset["approach_progress_weight"],
        brace_reward={**BRACE_REWARD_DEFAULTS, **preset["brace_reward"]},
    )
    if course == "low":
        cfg["climbing"]["wall_brace"]["initial_slopes"] = preset["low_slope_starts"]


def independent_mani(task):
    return isinstance(task, ManiRSITask) and task.rsi.get("independent_actor", False)


def configure_loco_only(cfg):
    overrides = yaml.safe_load((CONFIGS / "ppo_loco_only.yaml").read_text())
    cfg["ppo"].update(overrides.pop("ppo"))
    cfg.update(overrides)
    cfg.pop("mani_spawn", None)


def model_groups(task):
    if isinstance(task, ManiRSITask):
        groups = {**GROUPS, "critic": [*GROUPS["critic"], "mani_geometry"]}
        if independent_mani(task):
            groups["actor"] = ["proprio", "task", "mani_geometry"]
        return groups
    return GROUPS


def task_class(cfg):
    if cfg.get("loco_only"):
        return LocoOnlyTask
    if cfg["climbing"].get("mani_rsi"):
        return ManiRSITask
    if cfg["climbing"].get("wall_brace"):
        return WallBraceTask
    return ButtonTask if cfg["climbing"].get("button_sequence") else DualHeadTask


def build_env(cfg, **kwargs):
    if task_class(cfg) is WallBraceTask:
        kwargs["reset"] = 0
    loco_only = task_class(cfg) is LocoOnlyTask
    if (loco_only or kwargs.get("command") is not None) and "sim_dt" not in kwargs:
        key = "sim_dt" if cfg.get("historical_loco") else "mani_sim_dt"
        kwargs["sim_dt"] = read_settings()[key]
    options = {name: cfg[name] for name in ("head_switch", "loco_command_curriculum")}
    options.update(
        head_routing=cfg.get("head_routing", "precontact"),
        mani_spawn=cfg.get("mani_spawn"),
        historical_loco=cfg.get("historical_loco", False),
    )
    friction = cfg.get("front_foot_ramp_friction")
    return climbing.build_env(
        cfg,
        **kwargs,
        task_type=task_class(cfg),
        loco_only=loco_only,
        task_options=options,
        settings_overrides={"mani": cfg["task_distribution"]},
        course_overrides={"start_distance": cfg["ordinary_start_distance"]},
        scene_overrides={"front_foot_ramp_friction": friction} if friction is not None else None,
    )


class DualHeadVector(climbing.ClimbingVector):
    def _split_observations(self, flat):
        obs = super()._split_observations(flat)
        for key in ("task_mode", "active_head"):
            obs[key] = obs[key].bool()
        return obs

    def _transition_info(self, step, obs):
        next_head = obs["active_head"].flatten()
        if step.final_observation is not None:
            # All terminated/truncated rows must report the pre-reset next head,
            # including a confirmation that completes on the timeout step.
            final_head = step.final_observation["obs"][:, -1].bool()
            next_head = torch.where(step.terminated | step.truncated, final_head, next_head)
        return {
            "terminated": step.terminated,
            "truncated": step.truncated,
            "next_active_head": next_head,
        }


def actor_options(task, cfg):
    noise = cfg["exploration"]
    if independent_mani(task):
        return {
            "initial_action": (
                (task.default - task.targets.midpoint) / task.targets.scale
            ).tolist(),
            "initial_std": (noise["mani_initial_std_rad"] / task.targets.scale).tolist(),
        }
    return {
        **({"mani_geometry_dim": GEOMETRY_DIM} if isinstance(task, ManiRSITask) else {}),
        "initial_action": ((task.default - task.targets.midpoint) / task.targets.scale).tolist(),
        "initial_std": [
            (noise[name] / task.targets.scale).tolist()
            for name in ("loco_initial_std_rad", "mani_initial_std_rad")
        ],
    }


def runner_config(vector, cfg):
    config = climbing.ppo_runner_config(vector, cfg)
    module = "supermimic.push_elevator.dual_head_ppo"
    config["obs_groups"] = model_groups(vector.unilab.task)
    config["actor"] = {
        "class_name": f"{module}:DualHeadActor",
        **actor_options(vector.unilab.task, cfg),
    }
    config["critic"] = {"class_name": f"{module}:DualValueCritic"}
    config["algorithm"]["class_name"] = f"{module}:DualHeadPPO"
    task = vector.unilab.task
    if independent_mani(task):
        network = "supermimic.push_elevator.independent_mani"
        config["actor"]["class_name"] = f"{network}:IndependentManiActor"
        config["critic"]["class_name"] = f"{network}:IndependentManiCritic"
        config["algorithm"].update(
            mani_only=True,
            task_fixed=True,
            max_update_kl=task.rsi["max_update_kl"],
            min_learning_rate=cfg["ppo"]["min_learning_rate"],
            max_learning_rate=cfg["ppo"]["max_learning_rate"],
        )
        return config
    if task_class(cfg) in (ButtonTask, WallBraceTask, ManiRSITask):
        config["algorithm"]["protect_loco"] = True
    if task_class(cfg) is ManiRSITask:
        config["algorithm"]["max_update_kl"] = cfg["climbing"]["mani_rsi"]["max_update_kl"]
    if task_class(cfg) is LocoOnlyTask:
        config["algorithm"].update(
            freeze_mani=True, max_update_kl=cfg["loco_only"]["max_update_kl"]
        )
    if vector.unilab.task.task_fixed:
        config["algorithm"]["task_fixed"] = True
    return config


def physical_action_scales(task):
    loco = task.velocity_params.action_scales if task.historical_loco else task.targets.scale
    return torch.stack((loco, task.targets.scale))


def policy_contract(task):
    return {
        **climbing.actor_contract(task),
        **(
            {
                "mani_geometry": GEOMETRY_WIDTHS,
                "architecture": "independent_mani_rsi/1"
                if independent_mani(task)
                else "frozen_loco_mani_rsi/1",
            }
            if isinstance(task, ManiRSITask)
            else {}
        ),
        **(
            {
                "loco_target": {
                    "mapping": "historical_go2_pd/1",
                    "scale_rad": task.velocity_params.action_scales.tolist(),
                    "soft_limits": task.velocity_params.soft_joint_limits.tolist(),
                }
            }
            if task.historical_loco
            else {}
        ),
        "task_ids": {"loco": LOCO_TASK, "mani": MANI_TASK},
        "head_ids": {"loco": LOCO_HEAD, "mani": MANI_HEAD},
        "previous_action": "executed_normalized_target",
        "head_switch": task.head_switch,
    }


def resume_contract(env, cfg, config):
    contract = {
        **climbing.resume_contract(env, cfg, config),
        "actor": policy_contract(env.task),
        "exploration": cfg["exploration"],
        "loco_command_curriculum": cfg["loco_command_curriculum"],
    }
    if isinstance(env.task, ManiRSITask):
        contract["rsi_bank_sha256"] = climbing.digest(ROOT / env.task.rsi["state_bank"])
    for key in ("head_routing", "mani_spawn"):
        if key in cfg:
            contract[key] = cfg[key]
    if "front_foot_ramp_friction" in cfg and env.task.guided:
        model = env.render_model
        wall = model.geom("support_surface")
        coefficients = {name: float(wall.friction[0]) for name in FEET[:2]}
        for i, j, friction in zip(
            model.pair_geom1, model.pair_geom2, model.pair_friction, strict=True
        ):
            if wall.id in (i, j):
                name = model.geom(j if i == wall.id else i).name
                if name in coefficients:
                    coefficients[name] = float(friction[0])
        contract["effective_front_foot_ramp_friction"] = coefficients
    return contract


def load_policy(env, cfg, payload):
    if payload["contract"]["actor"] != policy_contract(env.task) or payload["contract"][
        "bank"
    ] != climbing.digest(climbing.BANK):
        raise ValueError("Dual-head PPO policy, switch rules or configuration bank differ")
    obs = DualHeadVector(env).get_observations()
    actor_type = IndependentManiActor if independent_mani(env.task) else DualHeadActor
    actor = actor_type(obs, model_groups(env.task), "actor", 12, **actor_options(env.task, cfg)).to(
        env.device
    )
    actor.load_state_dict(payload["rsl"]["actor_state_dict"], strict=True)
    return actor.eval()


@torch.no_grad()
def initialize_independent_mani(args, runner, device):
    vector, alg = runner.env, runner.alg
    task = vector.unilab.task
    if task.bank.fixed_key is None:
        task.seed_course()
        vector.unilab.reset()
    if not task.mode.all() or not task.active_head.all() or alg.optimizer.state:
        raise RuntimeError("Expected all Mani worlds and a fresh optimizer")
    if not all(p.requires_grad for model in (alg.actor, alg.critic) for p in model.parameters()):
        raise RuntimeError("Independent Mani must optimize all Actor and Critic parameters")
    targets = task.decode_targets(alg.actor(vector.get_observations()))
    error = float((targets - task.default).abs().max())
    if error > 0.03:
        raise RuntimeError(f"Initial mean target is {error:.3f} rad away from default stance")
    std = alg.actor.exploration_std() * task.targets.scale
    torch.testing.assert_close(std, torch.full_like(std, 0.075))
    return {
        "initialization": "independent_mani_from_scratch",
        "initial_mani_worlds": task.n,
        "initial_reset_counts": torch.bincount(task.reset_kind, minlength=3).tolist(),
        "initial_slope_counts": dict(
            zip(
                map(str, task.slopes),
                torch.bincount(task.terrain_level, minlength=len(task.slopes)).tolist(),
                strict=True,
            )
        ),
        "initial_mean_target_max_error_rad": error,
        "initial_std_rad": std.tolist(),
        "actor_parameters": sum(p.numel() for p in alg.actor.parameters()),
        "critic_parameters": sum(p.numel() for p in alg.critic.parameters()),
    }


def train_from_scratch(args, runner, device):
    task = runner.env.unilab.task
    alg = runner.alg
    std_rad = alg.actor.exploration_std().detach() * physical_action_scales(task)
    expected = std_rad.new_tensor([0.075, 0.15])[:, None].expand_as(std_rad)
    torch.testing.assert_close(std_rad, expected)
    if int(task.mode.sum()) * 2 != task.n or alg.optimizer.state:
        raise RuntimeError("Expected equal task allocation and an unused PPO optimizer")
    if (task.mode & (task.reset_kind == 2)).any():
        raise RuntimeError("Fresh dual-head runs must start from a four-foot standing reset")
    return {
        "initialization": "from_scratch",
        "initial_loco_worlds": task.n // 2,
        "initial_mani_worlds": task.n // 2,
        "initial_ordinary_mani_worlds": int((task.mode & (task.reset_kind == 0)).sum()),
        "initial_wall_front_mani_worlds": int((task.mode & (task.reset_kind == 1)).sum()),
        "initial_direct_mani_worlds": int(task.direct_mani.sum()),
        "initial_std_rad": std_rad.tolist(),
    }


def initialize_from_model(path, runner, *, copy_loco_head=False):
    """Load compatible policy/value parameters into a fresh PPO run."""
    payload = read_checkpoint(path)
    task = runner.env.unilab.task
    contract = payload["contract"]
    config = runner.cfg
    rsi = isinstance(task, ManiRSITask)
    if rsi and task.button_sequence and not payload["run_config"]["climbing"].get("mani_rsi"):
        raise ValueError("Start Phase B from a Phase A or B Mani RSI checkpoint")
    legacy = rsi and "mani_geometry" not in contract["actor"]
    if copy_loco_head and task.historical_loco:
        raise ValueError("Historical Loco and Mani use different physical action mappings")
    if copy_loco_head and (not legacy or not payload["run_config"].get("loco_only")):
        raise ValueError("Loco-to-Mani Head initialization requires a Stage 0 source and Mani RSI")
    expected_actor = policy_contract(task)
    if legacy:
        expected_actor.pop("mani_geometry")
        expected_actor.pop("architecture")
        expected_actor["obs"].pop("mani_geometry")
    compatible = (
        contract["actor"] == expected_actor
        and contract["bank"] == climbing.digest(climbing.BANK)
        and (
            legacy
            or all(
                contract["ppo"][name] == config[name] for name in ("actor", "critic", "obs_groups")
            )
        )
    )
    if not compatible:
        raise ValueError("Init-model robot, bank, observation groups or model contract differs")
    alg = runner.alg
    if alg.optimizer.state or task.success_count.any() or task.terrain_level.any():
        raise RuntimeError("Init-model requires a fresh optimizer and unpromoted curriculum")
    for state in ("actor_state_dict", "critic_state_dict"):
        if not all(torch.isfinite(tensor).all() for tensor in payload["rsl"][state].values()):
            raise ValueError(f"Non-finite parameters in {state}")
    parameters = dict(payload["rsl"])
    if legacy:
        for group, name in (
            ("actor_state_dict", "mani_head.0.weight"),
            ("critic_state_dict", "mlp.1.weight"),
        ):
            state = dict(parameters[group])
            state[name] = torch.nn.functional.pad(state[name], (0, GEOMETRY_DIM))
            if group == "critic_state_dict":
                state["mlp.0.scale"] = torch.nn.functional.pad(
                    state["mlp.0.scale"], (0, GEOMETRY_DIM), value=1
                )
            parameters[group] = state
    if copy_loco_head:
        state = dict(parameters["actor_state_dict"])
        for name in ("0.weight", "0.bias", "2.weight", "2.bias"):
            value = state[f"loco_head.{name}"]
            state[f"mani_head.{name}"] = (
                torch.nn.functional.pad(value, (0, GEOMETRY_DIM)) if name == "0.weight" else value
            )
        parameters["actor_state_dict"] = state
    loco_only = isinstance(task, LocoOnlyTask)
    if loco_only:
        obs = runner.env.get_observations()
        source_actor = load_policy(runner.env.unilab, payload["run_config"], payload)
        with torch.no_grad():
            before = source_actor(obs)
    alg.load(parameters, {"actor": True, "critic": True}, strict=True)
    equivalence = {}
    with torch.no_grad():
        if loco_only:
            after = alg.actor(obs)
            torch.testing.assert_close(after, before, atol=0, rtol=0)
            torch.testing.assert_close(
                task.decode_targets(after), task.decode_targets(before), atol=0, rtol=0
            )
            torch.testing.assert_close(
                alg.actor.log_std_loco, source_actor.log_std_loco, atol=0, rtol=0
            )
            equivalence["initial_loco_action_max_abs_delta"] = float((after - before).abs().max())
        if copy_loco_head:
            z = torch.randn(32, 512, device=task.device)
            geometry = z.new_zeros(32, GEOMETRY_DIM)
            loco = alg.actor.loco_head(z).tanh()
            mani = alg.actor.mani_head(torch.cat((z, geometry), -1)).tanh()
            torch.testing.assert_close(loco, mani, atol=2e-6, rtol=0)
            equivalence["initial_same_latent_mani_max_abs_delta"] = float((loco - mani).abs().max())
            torch.testing.assert_close(
                alg.actor.log_std_mani,
                payload["rsl"]["actor_state_dict"]["log_std_mani"].to(task.device),
                atol=0,
                rtol=0,
            )
    if rsi:
        if task.bank.fixed_key is None:
            task.seed_course()
        runner.env.unilab.reset()
    elif isinstance(task, WallBraceTask):
        with torch.no_grad():
            alg.actor.log_std_loco.add_(math.log(task.climbing["wall_brace"]["loco_noise_scale"]))
            alg.actor.log_std_mani.add_(math.log(task.climbing["wall_brace"]["std_scale"]))
            task.seed_course()
        runner.env.unilab.reset()
    elif isinstance(task, ButtonTask):
        with torch.no_grad():
            alg.actor.log_std_mani.add_(math.log(0.55))
        # Include the previously unseen 40-degree level without losing lower levels.
        levels = task.terrain_level[task.mode]
        task.terrain_level[task.mode] = torch.arange(len(levels), device=task.device) % 4
        runner.env.unilab.reset()
    std_rad = alg.actor.exploration_std().detach() * physical_action_scales(task)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, cwd=ROOT, capture_output=True, text=True
    )
    return {
        **equivalence,
        **(
            {
                "mani_migration": "loco_head_copy"
                if copy_loco_head
                else "zero_columns_same_checkpoint"
                if legacy
                else "same_architecture"
            }
            if rsi
            else {}
        ),
        "initialization": "init_model",
        "source": str(path.resolve()),
        "source_sha256": climbing.digest(path),
        "source_update": payload["update"],
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "initial_std_rad": std_rad.tolist(),
    }


def ppo_update(vector, runner, rollout_steps):
    alg = runner.alg
    alg.train_mode()
    obs = vector.get_observations()
    task = vector.unilab.task
    sums = torch.zeros(2, device=vector.device)
    phase_start = time.monotonic()
    reward_totals = {}
    with torch.inference_mode():
        for _ in range(rollout_steps):
            raw_action = alg.act(obs)
            obs, reward, done, extra = vector.step(raw_action)
            if isinstance(task, ManiRSITask):
                for name, value in task.last_terms.items():
                    if name not in reward_totals:
                        reward_totals[name] = torch.stack((value.abs().sum(), value.sum()))
                    else:
                        reward_totals[name].add_(torch.stack((value.abs().sum(), value.sum())))
            sums.add_(
                torch.stack(
                    (
                        reward.sum(),
                        (raw_action.abs() >= 0.98).float().mean(-1).sum(),
                    )
                )
            )
            alg.process_env_step(obs, reward, done, extra)
        if task.device.type == "cuda":
            torch.cuda.synchronize(task.device)
        collection_seconds = time.monotonic() - phase_start
        alg.compute_returns(obs)
        st = alg.storage
        valid = torch.stack(
            [
                torch.isfinite(t).all()
                for t in (
                    st.actions,
                    st.actions_log_prob,
                    st.returns,
                    st.advantages,
                    st.rewards,
                    st.values,
                    *st.distribution_params,
                    *st.observations.values(),
                    *obs.values(),
                )
            ]
        ).all()
        if not valid:
            raise RuntimeError("Non-finite PPO rollout, action distribution, or GAE")
        head = st.observations["active_head"].squeeze(-1)
        mode = st.observations["task_mode"].squeeze(-1)
        flags = alg.transition_outcomes
        invalid_route = (
            (head != mode) | (flags["next_active_head"] != mode)
            if task.task_fixed
            else (head & ~mode) | (head & ~flags["next_active_head"])
        )
        if isinstance(task, LocoOnlyTask):
            invalid_route |= head | mode | flags["next_active_head"]
        if independent_mani(task):
            invalid_route |= ~head | ~mode | ~flags["next_active_head"]
        if (
            invalid_route
            | (st.dones.squeeze(-1).bool() != (flags["terminated"] | flags["truncated"]))
        ).any():
            raise RuntimeError("PPO rollout contains an invalid head route or done flag")
        if overflow := int(vector.unilab.overflow):
            raise RuntimeError(f"MJWarp buffer overflow mask {overflow:#x}")

    solo = independent_mani(task)
    if solo:
        probes = {
            f"{kind}/{name}": layer.weight
            for kind, model in (("actor", alg.actor), ("critic", alg.critic))
            for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.Linear)
        }
        probes["mani_log_std"] = alg.actor.log_std_mani
    else:
        probes = {
            "actor_backbone": alg.actor.mlp[1].weight,
            "loco_actor": alg.actor.loco_head[-1].weight,
            "mani_actor": alg.actor.mani_head[-1].weight,
            **(
                {"mani_geometry": alg.actor.mani_head[0].weight[:, 512:]}
                if isinstance(task, ManiRSITask)
                else {}
            ),
            "critic_backbone": alg.critic.mlp[1].weight,
            "loco_value": alg.critic.loco_value[-1].weight,
            "mani_value": alg.critic.mani_value[-1].weight,
            "loco_log_std": alg.actor.log_std_loco,
            "mani_log_std": alg.actor.log_std_mani,
        }
    before = {key: value.detach().clone() for key, value in probes.items()}
    optimization_start = time.monotonic()
    stats = alg.update()
    if task.device.type == "cuda":
        torch.cuda.synchronize(task.device)
    optimization_seconds = time.monotonic() - optimization_start
    transitions = vector.num_envs * rollout_steps
    with torch.inference_mode():
        if not torch.stack(
            [
                torch.isfinite(p).all()
                for model in (alg.actor, alg.critic)
                for p in model.parameters()
            ]
        ).all():
            raise RuntimeError("Non-finite PPO Actor or Critic weights")
        changes = torch.stack(
            [(value - before[name]).abs().max() for name, value in probes.items()]
        )
        stats.update(
            {
                f"head/{name}_parameter_change": delta
                for name, delta in zip(probes, changes.tolist(), strict=True)
            }
        )
        std = alg.actor.exploration_std()
        for name in ("loco", "mani"):
            stats[f"head/{name}_sample_fraction"] = stats[f"head/{name}_samples"] / transitions
        if solo:
            stats["head/mani_action_std"] = float(std.mean())
            stats["head/mani_action_std_rad"] = float((std * task.targets.scale).mean())
        else:
            normalized = std.mean(-1).tolist()
            radians = (std * physical_action_scales(task)).mean(-1).tolist()
            for i, name in enumerate(("loco", "mani")):
                stats[f"head/{name}_action_std"] = normalized[i]
                stats[f"head/{name}_action_std_rad"] = radians[i]
        stats.update(
            {
                "ppo/mean_reward": float(sums[0] / transitions),
                "ppo/action_saturation": float(sums[1] / transitions),
                "ppo/learning_rate": alg.learning_rate,
                "ppo/minibatches_per_epoch": alg.num_mini_batches,
                "performance/collection_seconds": collection_seconds,
                "performance/collection_transitions_per_second": transitions / collection_seconds,
                "performance/ppo_optimization_seconds": optimization_seconds,
                "performance/ppo_update_seconds": time.monotonic() - phase_start,
            }
        )
    if reward_totals:
        for name, (absolute, signed) in zip(
            reward_totals,
            (torch.stack(tuple(reward_totals.values())) / transitions).tolist(),
            strict=True,
        ):
            stats[f"reward_abs/{name}"] = absolute
            stats[f"reward_signed/{name}"] = signed
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError("Non-finite PPO metrics")
    return stats


def train(args, cfg):
    fixed = cfg.get("head_routing") == "task_fixed"
    solo = cfg["climbing"].get("mani_rsi", {}).get("independent_actor", False)
    initial = initialize_independent_mani if solo else train_from_scratch
    if args.init_model:

        def initial(args, runner, device):
            return initialize_from_model(
                args.init_model, runner, copy_loco_head=args.mani_head_init == "loco"
            )

    button = cfg["climbing"].get("button_sequence", False)
    wall = task_class(cfg) is WallBraceTask
    loco_only = task_class(cfg) is LocoOnlyTask
    recipe = climbing.TrainingRecipe(
        schema=SCHEMA,
        algorithm_name="PPO (Loco only)"
        if loco_only
        else "PPO (Independent Mani RSI)"
        if solo
        else "PPO (Mani RSI)"
        if task_class(cfg) is ManiRSITask
        else "PPO (Wall brace)"
        if wall
        else "PPO (Button sequence)"
        if button
        else "PPO (Full Mani)"
        if fixed
        else "PPO (Dual Head)",
        build=partial(build_env, backend=args.backend),
        vector=DualHeadVector,
        configure=runner_config,
        contract=resume_contract,
        initialize=initial,
        update=ppo_update,
        checkpoint_minutes=(30, 60, 90, 120)
        if loco_only
        else (15, 30, 60, 90, 120)
        if fixed or button or wall
        else (30, 60, 120, 180, 240),
        retain_initial_checkpoint=fixed or button or wall,
        flat_loco=loco_only,
    )
    climbing.train(args, cfg, recipe)
