"""Go2W environment, reusing the established direct-task transition lifecycle."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import torch
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.managers import TerminationTermCfg

from unisupermimic.tasks.velocity.go2.env import Go2VelocityEnv
from unisupermimic.tasks.velocity.go2.heightfield import TerrainHeightField
from unisupermimic.tasks.velocity.go2.manager_terms import flat_domain_boundary

from .contract import (
    EFFORT,
    JOINTS,
    LAYOUT,
    LEG_JOINTS,
    MODEL,
    POLICY_SPEC,
    TGI_CHECKPOINT_SCHEMA,
    TGI_V2_CHECKPOINT_SCHEMA,
    WHEEL_JOINTS,
    soft_limits,
)
from .terrain import Go2WTerrainCurriculum, mixed_terrain, terrain_contract


def validate_model(path):
    """Tiny XML-only audit, before backend construction; no simulator imports."""
    root = ET.parse(path).getroot()
    names = [j.get("name") for j in root.findall(".//worldbody//joint")]
    if set(names) != set(JOINTS) or len(names) != 16:
        raise ValueError("Go2W physical joint names differ from compact state/action protocol")
    motors = list(root.find("actuator"))
    if len(motors) != 16 or {m.get("joint") for m in motors} != set(JOINTS):
        raise ValueError("Expected exactly one torque motor per Go2W joint")
    for motor in motors:
        if (
            motor.tag != "motor"
            or motor.get("gear") != "1"
            or motor.get("name") != motor.get("joint")
        ):
            raise ValueError("Expected named gear=1 torque motors")
        effort = EFFORT[JOINTS.index(motor.get("joint"))]
        inherited = "-45.43 45.43" if motor.get("class") == "knee" else "-23.7 23.7"
        if tuple(map(float, motor.get("ctrlrange", inherited).split())) != (-effort, effort):
            raise ValueError("Go2W model motor effort limits changed")
    for joint in root.findall(".//worldbody//joint"):
        if joint.get("name") in WHEEL_JOINTS and (
            joint.get("axis") != "0 1 0" or joint.get("limited") != "false"
        ):
            raise ValueError("Go2W wheels must be continuous Y-axis hinges")
    mesh = root.find("asset/mesh")
    mesh_path = Path(path).parent / root.find("compiler").get("meshdir", "") / mesh.get("file")
    provenance = json.loads((MODEL.parent / "provenance.json").read_text())
    if hashlib.sha256(mesh_path.read_bytes()).hexdigest() != provenance["wheel_sha256"]:
        raise ValueError("Go2W wheel collision asset fingerprint changed")


class Go2WVelocityEnv(Go2VelocityEnv):
    """Parent supplies pre/post/reset snapshots, replay commands and executed actions.

    These methods have no joint-width assumptions. Model/command/action/reward
    owners are all Go2W-specific; no Go2 environment factory is invoked.
    """

    def close(self):
        try:
            super().close()
        finally:
            assets = getattr(self, "_tgi_scene_assets", None)
            if assets is not None:
                assets.cleanup()

    def apply_substep_action(self):
        ctrl = super().apply_substep_action()
        c = self.command_manager.get_term("velocity")
        if c.mdp.grounding:
            from .tgi_contacts import CONTACT_NAMES, nonwheel_peak

            # Parent refreshed the packet after the previous substep. The physics
            # receipt has ordered device reads without a host synchronization.
            names = CONTACT_NAMES[4:]
            values = self.scene.read_plan.sensor_tensor_views(c.robot, names).values
            peak, valid = nonwheel_peak(torch.stack([values[name] for name in names], -2))
            self.tgi_earlier_peak.copy_(torch.maximum(self.tgi_earlier_peak, peak))
            self.tgi_earlier_valid.logical_and_(valid)
        return ctrl

    def _compute_termination_and_reset_flags(self):
        c = self.command_manager.get_term("velocity")
        if c.mdp.grounding:
            from .manager_terms import fallen as physical_fallen
            from .tgi_contacts import CONTACT_NAMES, contact_labels
            from .tgi_curriculum import physical_success

            views = self.scene.read_plan.sensor_tensor_views(c.robot, CONTACT_NAMES)
            sensors = torch.stack([views.values[name] for name in CONTACT_NAMES], -2)
            state = c.state()
            contacts = contact_labels(
                sensors, state[1], self.tgi_previous_contact, c.ep_step == 0, state[2][:, 2],
                c.mdp.grounding, earlier=(self.tgi_earlier_peak, self.tgi_earlier_valid),
            )
            self.tgi_previous_contact.copy_(contacts["wheel_contact"])
            fallen = physical_fallen(self)
            c.success_event.copy_(physical_success(c, state, contacts, fallen))
            c.curriculum.traversal_success |= c.success_event
            c.curriculum.episode_collision |= contacts["nonwheel_collision"][:, 1]
            c.curriculum.support_steps += (
                contacts["contact_valid"] & (contacts["wheel_contact"].sum(-1) >= 2)
            )
            self.velocity_terrain_tags.update(
                contacts, traversal_success=c.success_event.clone(), physical_fall=fallen
            )
        super()._compute_termination_and_reset_flags()
        if c.mdp.grounding:
            c.curriculum.episode_timeout |= self.termination_manager.get_term("time_out")
        if c.cfg.unified_curriculum and c.curriculum is not None:
            c.curriculum.episode_ended.copy_(self.reset_buf)

    def reset(self, env_ids=None, *, seed=None, options=None):
        # Explicit/manual reset is not a completed physical episode.
        c = self.command_manager.get_term("velocity")
        if (
            c.cfg.unified_curriculum
            and c.curriculum is not None
            and not self._autoreset_reset_active
        ):
            if env_ids is None:
                c.curriculum.episode_ended.fill_(False)
            else:
                c.curriculum.episode_ended[env_ids] = False
        return super().reset(env_ids, seed=seed, options=options)

    def apply_action(self, actions, state):
        result = super().apply_action(actions, state)
        c = self.command_manager.get_term("velocity")
        if c.cfg.unified_curriculum:
            self.velocity_terrain_tags.update(
                traversal=c.traversal.clone(),
                target_id=c.target_id.clone(),
                success_peak=c.success_peak.clone(),
            )
        if c.mdp.grounding:
            from .tgi_curriculum import pure_skill

            self.tgi_earlier_peak.zero_()
            self.tgi_earlier_valid.fill_(True)
            skill = pure_skill(c.g[:, :3])
            speed_level = c.curriculum.flat_levels.gather(1, skill.clamp_min(0)[:, None])[:, 0]
            self.velocity_terrain_tags["command_speed_level"] = torch.where(
                (c.command_domain == 0) & (skill >= 0), speed_level.div(3, rounding_mode="floor"), -1
            )
        if c.reference_collection is not None:
            self.velocity_terrain_tags.update(c.reference_collection.tags(c))
        return result

    @staticmethod
    def validate_distribution_migration(old, new):
        from .checkpoint import validate_stage_migration

        validate_stage_migration(old, new)

    def prepare_supermimic_iteration(self, learner):
        from .diagnostics import begin_iteration

        if self.supermimic_mdp.grounding:
            from .tgi_logging import begin_iteration as begin_tgi

            self.action_manager.get_term("mixed").noise_multiplier = (
                self.supermimic_mdp.grounding.noise_schedule.multiplier(learner.iteration)
            )
            begin_tgi(self, learner)
        else:
            begin_iteration(self, learner)

    def finish_supermimic_iteration(self, learner):
        from .diagnostics import finish_iteration

        if self.supermimic_mdp.grounding:
            from .tgi_logging import finish_iteration as finish_tgi

            finish_tgi(self, learner)
        else:
            finish_iteration(self, learner)

    def set_collection_exploration(self, standard_deviation):
        self.action_manager.get_term("mixed").collection_noise_std = float(standard_deviation)

    @property
    def supermimic_contract(self):
        cfg = self.cfg
        paths = (Path(cfg.scene.model_file), MODEL.parent / "assets/wheel.stl")
        contract = {
            "schema": "go2w_velocity_supermimic_v2",
            "task": "Go2WVelocitySuperMimic",
            "state_layout": asdict(LAYOUT),
            "state": "p_world,quat_wxyz,v_world,w_world,q_leg12,qd_leg12,qd_wheel4",
            "state_coordinates": "world",
            "actor": asdict(self.supermimic_mdp.policy_spec),
            "actor_observations": "q_leg-default,qd_leg,qd_wheel,imu_omega,projected_gravity,executed_action",
            "joints": list(JOINTS),
            "position_joints": list(LEG_JOINTS),
            "wheel_joints": list(WHEEL_JOINTS),
            "physical_qpos_joints": [
                j.get("name") for j in ET.parse(paths[0]).getroot().findall(".//worldbody//joint")
            ],
            "physical_actuators": [
                m.get("name") for m in ET.parse(paths[0]).getroot().find("actuator")
            ],
            "control_protocol": "substep_effort;leg_position_PD;wheel_velocity_PD;gear1;saturated_v1",
            "actions": {name: asdict(term) for name, term in cfg.actions.items()},
            "commands": asdict(cfg.commands["velocity"]),
            "reward": asdict(self.supermimic_mdp.reward_cfg),
            "reward_protocol": "terrain_plane_alignment_domain_penalties_v2_no_target_detach",
            "curriculum_protocol": "wm_coverage_then_skill_v2_episode_fixed_domain",
            "reward_manager": {name: asdict(term) for name, term in cfg.rewards.items()},
            "terminations": {name: asdict(term) for name, term in cfg.terminations.items()},
            "context": "nominal_physics_empty_context",
            "model_assets_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            },
            "terrain": terrain_contract(cfg.scene.terrain),
            "terrain_fingerprint": self.supermimic_mdp.terrain.fingerprint,
            "terrain_sensor": "world_collision_triangles;predicted_pose_each_step;11x7_yaw_scan",
            "real_torque": "last_substep_jointactuatorfrc_noiseless",
            "imagined_torque": "same_saturated_mixed_PD_at_predicted_endpoint",
            "acceleration": "control_period_finite_difference",
            "sim_dt": cfg.sim_dt,
            "ctrl_dt": cfg.ctrl_dt,
            "max_episode_seconds": cfg.max_episode_seconds,
            "auto_reset": cfg.auto_reset,
            "events": {name: asdict(term) for name, term in cfg.events.items()},
        }
        # Learner additionally strictly checks structured integration,
        # terrain conditioning/gradients, history, and network sizes on resume.
        # Preserve the exact default v2 contract for existing checkpoints.
        if not cfg.commands["velocity"].persistent_wm_coverage:
            contract["commands"].pop("persistent_wm_coverage")
        else:
            contract["curriculum_protocol"] = "persistent_wm_eighth_domain_level_quotas"
        for reward in (contract["reward"], contract["commands"]["reward"]):
            if tuple(reward["stair_axis_scale"]) == (0.60, 1.0, 1.0):
                reward.pop("stair_axis_scale")
            if not cfg.commands["velocity"].unified_curriculum:
                for key in (
                    "wheel_radius",
                    "wheel_consistency",
                    "side_drift",
                    "stair_progress",
                    "stair_success",
                    "progress_gamma",
                ):
                    reward.pop(key)
            if reward["stop_reward_command_sigma"] == reward["stop_command_sigma"]:
                reward.pop("stop_reward_command_sigma")
            if not any(reward["tracking_error_cost"]):
                reward.pop("tracking_error_cost")
            if not reward["physical_leg_action_rate"]:
                reward.pop("physical_leg_action_rate")
        if cfg.commands["velocity"].actor_level_lookahead == 0:
            contract["commands"].pop("actor_level_lookahead")
        if not cfg.commands["velocity"].terrain_mode_conditioning:
            contract["commands"].pop("terrain_mode_conditioning")
        else:
            contract["terrain_mode"] = {
                "names": ["flat", "rough", "slope", "stair"],
                "domain_to_mode": [0, 1, 2, 2, 3, 3],
                "source": "environment_task_manager; deployment_requires_explicit_mode",
                "goal": "velocity3_then_mode_onehot4",
            }
        if not cfg.commands["velocity"].unified_curriculum:
            contract["commands"].pop("unified_curriculum")
            contract["commands"].pop("curriculum")
        else:
            contract["curriculum_protocol"] = "per_env_episode_distance_fixed_domain_v1"
            contract["reward_protocol"] = "shared_endpoint_PD_traversal_potential_once_budget"
            contract["traversal_protocol"] = (
                "target10;immutable_episode;success_hold10;no_actor_target"
            )
        command = cfg.commands["velocity"]
        if command.grounding.enabled:
            contract.update(
                schema=TGI_CHECKPOINT_SCHEMA,
                terrain_sensor="compiled_heightfield_triangles_and_vertical_boxes;predicted_pose_each_step",
                collision_geometry="shared_zero_margin_single_ccd;0.125m_physical_heightfield",
                reward_protocol="adaptive_rates_at_control_dt;severe_collision_event;detached_actor_survival",
                curriculum_protocol="fixed_eight_domains;physical_six_levels;independent_signed_speed",
                contact_protocol="native_last_wheel_force;max_nonwheel_all_substeps;body_frame_newtons_asinh",
            )
        else:
            from .curriculum import curriculum_config

            contract["commands"].pop("grounding")
            if command.unified_curriculum:
                contract["commands"]["curriculum"] = curriculum_config(command.curriculum)
        control = contract["actions"]["mixed"]["control"]
        mixed = cfg.actions["mixed"].control
        if mixed.leg_action_mode != "per_joint_offset":
            # The explicit full-range alias has the same physical protocol as V1.
            control["full_leg_target_range"] = mixed.uses_full_range
            control.pop("leg_action_mode")
            control.pop("leg_action_scales")
            grounding = contract["commands"].get("grounding")
            if grounding is not None:
                for key in ("hip_noise", "thigh_noise", "calf_noise"):
                    if grounding[key] is None:
                        grounding.pop(key)
                if not command.grounding.noise_schedule.enabled:
                    grounding.pop("noise_schedule")
                if grounding["severe_pos_weight"] == 1.0:
                    grounding.pop("severe_pos_weight")
        else:
            contract["schema"] = TGI_V2_CHECKPOINT_SCHEMA
            contract["actuator_target_order"] = list(self.backend.get_actuator_joint_names())
            contract["leg_limits_rad"] = soft_limits(fraction=mixed.leg_limit_fraction).tolist()
        if not control["full_leg_target_range"] and control["leg_limit_fraction"] == 0.90:
            control.pop("full_leg_target_range")
            control.pop("leg_limit_fraction")
        if mixed.uses_full_range:
            contract["control_protocol"] = (
                "substep_effort;leg_default_centered_joint_range_PD;wheel_velocity_PD;gear1;saturated"
            )
        elif mixed.leg_action_mode == "per_joint_offset":
            contract["control_protocol"] = (
                "substep_effort;per_joint_leg_offset_PD;wheel_velocity_PD;gear1;saturated"
            )
        if command.grounding.enabled:
            contract["control_protocol"] += ";backend_order_resolved_by_joint_name"
        if command.reference_tracking:
            from .reference_tracking import SCALES, TRACKING_WEIGHTS

            collection = self.reference_collection
            contract["schema"] = "go2w_flat_reference_tracking_v1"
            contract["reward_protocol"] = "pure_flat_reference_tracking_v1"
            contract["curriculum_protocol"] = "single_axis_motion_bank_exact_match"
            contract["reference_tracking"] = {
                "bank_path": command.reference_bank,
                "bank_identity": None if collection is None else collection.bank.identity,
                "validation_level": "kinematic_only",
                "physics_validated": False,
                "rsi_fraction": command.rsi_fraction,
                "weights": TRACKING_WEIGHTS,
                "scales": SCALES,
                "phase_protocol": "replay_next_frame_and_contiguous_h32",
            }
        return json.loads(
            json.dumps(
                contract,
                default=lambda x: f"{x.__module__}.{x.__qualname__}" if callable(x) else str(x),
            )
        )


def make_go2w_env(cfg, num_envs=1, backend_type="mujoco"):
    c = cfg.commands["velocity"]
    if c.actor_level_lookahead not in (0, 1):
        raise ValueError("Go2W actor starts admit at most one level beyond measured mastery")
    grounded = c.grounding.enabled
    if cfg.actions["mixed"].control.leg_action_mode != "legacy" and not grounded:
        raise ValueError("Explicit V2 actuator mapping requires the TGI profile")
    if backend_type not in (("mujoco", "mjwarp") if grounded else ("mujoco",)):
        raise NotImplementedError("Go2W supports MuJoCo and V1 supports MuJoCo Warp")
    if grounded:
        c.grounding.validate()
        if c.terrain_mode_conditioning or not c.unified_curriculum:
            raise ValueError("TGI requires pure velocity goals and unified physical terrain")
        if cfg.max_episode_seconds != c.grounding.terrain_seconds:
            raise ValueError("TGI environment maximum must match the terrain timeout")
    if (
        set(cfg.actions) != {"mixed"}
        or set(cfg.rewards) != {"velocity"}
        or cfg.rewards["velocity"].weight != 1
        or cfg.scale_rewards_by_dt
    ):
        raise ValueError("Go2W requires one mixed action and dt-scaled shared velocity reward")
    if cfg.sim_dt != 0.005 or cfg.ctrl_dt != 0.02 or cfg.actions["mixed"].control.dt != cfg.ctrl_dt:
        raise ValueError("Go2W v2 requires sim_dt=.005 and control/reward dt=.02")
    unified = c.unified_curriculum
    if c.terrain_profile != "mixed" or c.terrain_max_level != (5 if grounded else 9 if unified else 7):
        raise ValueError("Go2W curriculum uses the same eight-level level0..7 mixed atlas")
    if c.sampler.terrain_level_count != (10 if unified else 8):
        raise ValueError("Go2W command sampler requires eight terrain levels")
    if c.sampler.terrain_hold_seconds < cfg.max_episode_seconds:
        raise ValueError("Terrain commands must span the whole episode")
    cfg.scene.model_file = str(MODEL.with_name("terrain_robot.xml"))
    if unified:
        from .manager_terms import traversal_finished
        from .terrain import unified_terrain

        cfg.scene.terrain = unified_terrain(c.terrain_seed, grounded=grounded)
        if grounded:
            from .manager_terms import tgi_illegal_collision, tgi_terrain_boundary

            cfg.terminations["illegal_collision"] = TerminationTermCfg(func=tgi_illegal_collision)
            cfg.terminations["terrain_domain_boundary"] = TerminationTermCfg(
                func=tgi_terrain_boundary, time_out=True
            )
        else:
            cfg.scene.fragment_files.append(str(MODEL.parents[2] / "terrains/go2w_traversal.xml"))
        cfg.terminations["traversal_finished"] = TerminationTermCfg(func=traversal_finished)
    else:
        cfg.scene.terrain = mixed_terrain(c.terrain_seed)
    if not grounded:
        cfg.terminations["flat_domain_boundary"] = TerminationTermCfg(
            func=flat_domain_boundary, time_out=True
        )
    validate_model(cfg.scene.model_file)
    cfg.validate()

    temporary = None
    backend = None
    terrain_cfg = cfg.scene.terrain
    try:
        scene = cfg.scene
        if grounded:
            from .tgi_atlas import materialize_grounded_scene

            temporary = TemporaryDirectory(prefix="go2w-tgi-scene-")
            compiled_model, origins = materialize_grounded_scene(scene, c.grounding, temporary.name)
            # UniSim MjWarp 2.7 accepts authored MJCF heightfields. Its internally
            # generated terrain path is unsupported. Both V1 backends get the same MJCF.
            scene = replace(
                scene, model_file=str(Path(temporary.name) / "scene.xml"),
                terrain=None, fragment_files=[],
            )
        backend = create_backend(
            backend_type,
            scene,
            num_envs,
            cfg.sim_dt,
            body_state_required=True,
            base_name="robot/base",
            **env_backend_kwargs(cfg),
        )
        try:
            if grounded:
                # The Go2W command owns atlas resets. The Manager terrain object
                # would otherwise require terrain metadata from the Warp adapter.
                cfg.scene.terrain = None
            env = Go2WVelocityEnv(cfg, backend, num_envs)
        finally:
            cfg.scene.terrain = terrain_cfg
        if not grounded:
            origins = backend.get_terrain_spawn_data().terrain_origins
            compiled_model = env.get_playback_model(0)
        command = env.command_manager.get_term("velocity")
        command.mdp.terrain = TerrainHeightField.from_mujoco(
            compiled_model,
            device=env.device,
            metadata={
                "seed": c.terrain_seed,
                "origins": origins.tolist(),
                "generator": terrain_contract(terrain_cfg),
            },
        )
        if grounded:
            from .tgi_atlas import GroundedHeightField
            from .tgi_curriculum import GroundedCurriculum

            command.mdp.terrain = GroundedHeightField.from_model(
                command.mdp.terrain, compiled_model, len(c.grounding.step_heights)
            )
            command.curriculum = GroundedCurriculum(
                num_envs, origins, c.curriculum, command.command_domain, env.device
            )
            env.tgi_previous_contact = torch.zeros((num_envs, 4), dtype=torch.bool, device=env.device)
            env.tgi_earlier_peak = torch.zeros(num_envs, device=env.device)
            env.tgi_earlier_valid = torch.ones(num_envs, dtype=torch.bool, device=env.device)
        elif unified:
            from .heightfield import TraversalHeightField

            command.mdp.terrain = TraversalHeightField.from_field(
                command.mdp.terrain, compiled_model
            )
            from .curriculum import UnifiedCurriculum

            command.curriculum = UnifiedCurriculum(
                num_envs, origins, c.curriculum, command.command_domain, env.device
            )
        else:
            command.curriculum = Go2WTerrainCurriculum(
                num_envs,
                origins,
                enabled=c.terrain_curriculum,
                fixed_level=c.terrain_fixed_level,
                max_level=c.terrain_max_level,
                recycle_probability=c.terrain_recycle_probability,
                phase=c.terrain_phase,
                coverage_weights=c.terrain_coverage_weights,
                min_episodes=c.terrain_min_episodes,
                target_progress=c.terrain_target_progress,
                flat_probability=0.0,
                device=env.device,
            )
        command.curriculum.fixed_domain = command.command_domain
        if c.persistent_wm_coverage and not unified:
            command.curriculum.configure_persistent_coverage()
        points = torch.as_tensor(origins.copy(), device=env.device, dtype=torch.float32)
        offsets = points.new_tensor([[-0.4, -0.25], [-0.4, 0.25], [0.4, -0.25], [0.4, 0.25]])
        ground = command.mdp.terrain.ground_height(points[..., None, :2] + offsets)
        if not torch.isfinite(ground).all() or (ground.amax(-1) - ground.amin(-1)).max() > 0.008:
            raise ValueError("Go2W terrain entry footprint must be finite and planar")
        if grounded:
            command.curriculum.origins[..., 2] = command.mdp.terrain.ground_height(
                command.curriculum.origins[..., :2]
            )
        else:
            command.curriculum.origins[..., 2] = command.mdp.terrain.ground_height(points[..., :2])
        env._tgi_scene_assets = temporary
        return env
    except BaseException:
        if backend is not None:
            backend.close()
        if temporary is not None:
            temporary.cleanup()
        raise
