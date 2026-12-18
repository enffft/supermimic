"""Unified local contact targets with physics-based sequence progress."""

import json
import math
from typing import ClassVar, NamedTuple

import torch
from unilab.utils.math import quat_apply, quat_apply_inverse

from ..climbing import command_limits
from ..teacher import flatten_history, proprio_frame
from ..unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from ..unilab.task import TaskState, rotate_inverse
from .data import SLOPES
from .pspi import OUTCOMES, PSPI

AUDIT_GEOMS = (
    "robot/Head_upper_collision",
    "robot/Head_lower_collision",
    *(
        f"robot/{leg}_{part}_collision"
        for leg in ("FL", "FR", "RL", "RR")
        for part in ("calf", "calflower", "calflower1")
    ),
)
ACTOR_GROUPS = ("proprio", "linear_velocity", "actual", "position", "normal")
STEP_METRICS = (
    "foot_error_m",
    "front_error_m",
    "rear_error_m",
    "forward_m",
    "joint_clip",
    "target_jump_rad",
    "sequence/current_progress",
    "sequence/physically_reached_progress",
    "sequence/final_goal_activation_rate",
)
EXPLORATION_STAGES = ("ground", "near_wall", "transition", "single", "dual", "stable")
TASK_REWARDS = ("reach", "hold", "stability", "posture")


class ResidualTargets(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor
    default: torch.Tensor
    scale: torch.Tensor

    def encode(self, target):
        return (target - self.default) / self.scale

    def decode(self, action):
        return (self.default + self.scale * action).clamp(self.lower, self.upper)


def contact_rewards(distance, correct, final, stability, joint_error, cfg):
    proximity = (-distance / cfg["hold_sigma_m"]).exp()
    hold = torch.where(final[:, None], 1 + cfg["hold_alpha"] * proximity, proximity)
    hold_weight = torch.where(final, cfg["hold"], cfg.get("ground_hold", cfg["hold"]))
    return (
        cfg["reach"] * (-distance / cfg["reach_sigma_m"]).exp().mean(-1),
        hold_weight * (correct * hold).mean(-1),
        cfg["stable"] * final * correct.all(-1) * stability,
        cfg["posture"]
        * final
        * correct[:, :2].all(-1)
        * (-joint_error / cfg["posture_sigma_rad"] ** 2).exp(),
    )


class ContactTrackerTask(TaskState):
    OBS_WIDTHS: ClassVar = dict(
        zip((*ACTOR_GROUPS, "privileged"), (230, 3, 12, 12, 12, 25), strict=True)
    )

    def __init__(
        self, env, model, *args, tracker, data_path, sequence_path, evaluation=None, **kwargs
    ):
        super().__init__(env, model, *args, **kwargs)
        self.tracker = tracker
        self.initial_single_foot_command = tracker["sequence"].get(
            "initial_single_foot_command", False
        )
        self.minimum_airborne_transfer = tracker["sequence"].get("minimum_airborne_transfer_m", 0.0)
        if self.initial_single_foot_command and tuple(tracker["stand_distance_m"]) != (
            0.725,
            0.725,
        ):
            raise ValueError(
                "Single-foot initial-command diagnostic uses the validated nominal standing start"
            )
        self.mode.fill_(True)
        limits = command_limits(model, self, tracker["joint_margin_rad"])
        self.targets = ResidualTargets(
            *limits, self.default, torch.full_like(self.default, tracker["action_scale_rad"])
        )
        self.audit_cols = self._index(
            [
                int(model.sensor(f"audit_{i}_{j}").adr[0])
                for i in range(2)
                for j in range(len(AUDIT_GEOMS))
            ]
        )
        goal_data = json.loads(data_path.read_text())
        self.standing_pose = self.default.new_tensor(goal_data["standing_pose"])
        bank = goal_data["slopes"]
        if tuple(row["slope"] for row in bank) != SLOPES:
            raise ValueError("Goal bank must cover every slope in order")
        self.goal_row = []
        records = []
        for row in bank:
            starts = len(records)
            records.extend(row["goals"])
            if len(records) == starts or any(
                r["hold"]["stable_seconds"] < 5 or r["hold"]["collision"] for r in row["goals"]
            ):
                raise ValueError(f"Unvalidated terminal goal at {row['slope']} degrees")
            self.goal_row.append((starts, len(records) - starts))
        self.goal_start = self._index([row[0] for row in self.goal_row])
        self.goal_count = self._index([row[1] for row in self.goal_row])
        self.positions, self.normals, self.references = (
            self.default.new_tensor([r[k] for r in records]) for k in ("goal", "normal", "pose")
        )
        rows = json.loads(sequence_path.read_text())["slopes"]
        if tuple(row["slope"] for row in rows) != SLOPES:
            raise ValueError("Ground sequences must cover every slope in order")
        counts = [len(row["nodes"]) for row in rows]
        if min(counts) < 2:
            raise ValueError("Every course needs ground contact transfers")
        self.sequence_counts = self._index(counts)
        self.sequence_positions = self.default.new_zeros((len(SLOPES), max(counts), 4, 3))
        self.sequence_base_x = self.default.new_zeros((len(SLOPES), max(counts)))
        self.sequence_slots = torch.arange(max(counts), device=self.device)
        for level, row in enumerate(rows):
            positions = self.default.new_tensor([node["position"] for node in row["nodes"]])
            x = self.default.new_tensor([node["pose"][0] for node in row["nodes"]])
            if not ((positions[..., 2] == 0).all() and (x.diff() >= 0).all()):
                raise ValueError("Ground contacts must be on the floor and point forward")
            self.sequence_positions[level, : len(x)] = positions
            self.sequence_base_x[level, : len(x)] = x
        self.sequence_valid = self.sequence_slots < self.sequence_counts[:, None]
        self.history = self.default.new_zeros((self.n, 5, 46))
        self.goal = torch.zeros_like(self.rows)  # Final goal identity; also determines ramp normal.
        self.active_index = torch.zeros_like(self.rows)
        self.reached_index = torch.full_like(self.rows, -1)
        self.group = torch.zeros_like(self.rows)
        self.age = torch.zeros_like(self.rows)
        self.node = torch.zeros_like(self.rows)
        self.peak = torch.zeros_like(self.rows)
        self.initial_progress = torch.zeros_like(self.rows)
        self.hold_peak_steps = torch.zeros_like(self.rows)
        self.hold_steps = round(5 / self.dt)
        self.promotion_steps = round(tracker["promotion_hold_seconds"] / self.dt)
        self.engaged = torch.zeros_like(self.mode)
        self.dual_engaged = torch.zeros_like(self.mode)
        self.head_hit = torch.zeros_like(self.mode)
        self.calf_hit = torch.zeros_like(self.mode)
        self.ended_collision = torch.zeros_like(self.mode)
        self.task_success = torch.zeros_like(self.mode)
        self.promotion_success = torch.zeros_like(self.mode)
        self.timed_out = torch.zeros_like(self.mode)
        self.needs_restore = torch.zeros_like(self.mode)
        self.restore_contacts = torch.zeros_like(self.mode)
        self.from_pool = torch.zeros_like(self.mode)
        self.saved_force = torch.zeros_like(self.contact_force)
        self.start_x = torch.zeros_like(self.slip)
        self.previous_ground_gap = torch.zeros_like(self.slip)
        self.start_feet = self.default.new_zeros((self.n, 4, 3))
        self.previous_ground_feet = torch.zeros_like(self.start_feet)
        self.ground_best_error = torch.zeros_like(self.start_feet[..., 0])
        self.ground_best_command = torch.full_like(self.rows, -1)
        self.swing_start = torch.zeros_like(self.start_feet)
        self.swing_last = torch.zeros_like(self.start_feet)
        self.swing_airborne = torch.zeros_like(self.start_feet[..., 0], dtype=torch.bool)
        self.swing_touchdown_pending = torch.zeros_like(self.swing_airborne)
        self.ground_landing = torch.zeros_like(self.mode)
        self.precise_hold = torch.zeros_like(self.rows)
        self.reached_precision = torch.zeros_like(self.mode)
        self.stage_reward = torch.zeros_like(self.slip)
        self.target_change = torch.zeros_like(self.previous_target)
        self.clipped = torch.zeros_like(self.previous_target, dtype=torch.bool)
        self.last_episode = self.default.new_zeros((self.n, len(OUTCOMES)))
        self.episode_count = torch.zeros_like(self.rows)
        self.control_step = 0
        self.update = 0
        self.evaluation = evaluation
        level, node = evaluation if evaluation is not None else (None, None)
        self.pspi = PSPI(counts, self.n, tracker["pspi"], self.device, self.generator, level, node)
        self.near_node = self.pspi.nodes.index("near_wall")
        last = self.sequence_counts - 1
        self.near_x = (
            self.sequence_base_x[self.sequence_counts.new_tensor(range(len(SLOPES))), last] - 0.035
        )
        self.ground_centers = self.sequence_positions + GO2_FOOT_RADIUS * self.up
        self.node_visit_counts = torch.zeros_like(self.pspi.count)
        self.step_dual = torch.zeros_like(self.mode)
        self.step_slip = torch.zeros_like(self.slip)
        self.step_target_jump = torch.zeros_like(self.slip)
        self.final_error = self.default.new_zeros((self.n, 4))
        self.resume_snapshot = None
        self.step_sums = self.default.new_zeros((self.pspi.groups, len(STEP_METRICS)))
        self.window_steps_by_group = torch.zeros_like(self.pspi.steps)
        self.window_episode_age = torch.zeros_like(self.pspi.steps)
        self.ground_diagnostic_names = (
            "actual_motion_rate",
            "first_foot_lift_rate",
            "first_foot_displacement_m",
            "target_foot_progress_m",
            "all_feet_position_match_rate",
            "all_feet_loaded_rate",
            "base_lag_pass_rate",
            "minimum_motion_pass_rate",
            "physical_visit_rate",
            "snapshot_capture_candidate_rate",
            "snapshot_capture_rate",
            "active_all_feet_position_match_rate",
            "active_base_lag_pass_rate",
            "landing_transfer_pass_rate",
            "active_error_FL_m",
            "active_error_FR_m",
            "active_error_RL_m",
            "active_error_RR_m",
        )
        self.ground_sums = self.default.new_zeros(
            (self.pspi.groups, len(self.ground_diagnostic_names))
        )
        self.ground_steps = torch.zeros_like(self.pspi.steps)
        self.ground_progress_weight = tracker["rewards"].get("ground_progress", 0.0)
        self.ground_swing_progress_weight = tracker["rewards"].get("ground_swing_progress", 0.0)
        if self.ground_swing_progress_weight and not self.minimum_airborne_transfer:
            raise ValueError("Ground swing progress requires measured ground transfer tracking")
        self.reward_names = (
            *TASK_REWARDS,
            "local_success",
            "final_activation",
            "success",
            "action_rate",
            "power",
            "limits",
            "slip",
            "safety",
            "timeout",
        )
        if self.ground_progress_weight:
            self.reward_names += ("ground_progress",)
        if self.ground_swing_progress_weight:
            self.reward_names += ("ground_swing_progress",)
        self.reward_sums = self.default.new_zeros((self.pspi.groups, len(self.reward_names)))
        self.terminal_goal = torch.zeros_like(self.rows)
        self.terminal_active = torch.zeros_like(self.rows)
        self.terminal_reached = torch.zeros_like(self.rows)
        self.terminal_hold = torch.zeros_like(self.rows)
        self.terminal_node = torch.zeros_like(self.rows)
        self.terminal_contact = torch.zeros_like(self.contact_force[:, 0, :, 0], dtype=torch.bool)

    def set_training_update(self, update):
        self.update = update

    _LIVE_FIELDS = (
        "goal",
        "active_index",
        "reached_index",
        "group",
        "terrain_level",
        "age",
        "node",
        "peak",
        "initial_progress",
        "from_pool",
        "hold",
        "hold_peak_steps",
        "precise_hold",
        "reached_precision",
        "engaged",
        "dual_engaged",
        "task_success",
        "promotion_success",
        "start_x",
        "start_feet",
        "episode_count",
    )
    _TRANSFER_FIELDS = (
        "swing_start",
        "swing_last",
        "swing_airborne",
        "swing_touchdown_pending",
        "ground_landing",
    )
    _SWING_REWARD_FIELDS = ("ground_best_error", "ground_best_command")

    def curriculum_state(self):
        return {
            "pspi": self.pspi.state_dict(),
            "control_step": self.control_step,
            "node_visit_counts": self.node_visit_counts,
            "live": {
                **{key: getattr(self, key) for key in self._LIVE_FIELDS},
                **(
                    {key: getattr(self, key) for key in self._TRANSFER_FIELDS}
                    if self.minimum_airborne_transfer
                    else {}
                ),
                **(
                    {key: getattr(self, key) for key in self._SWING_REWARD_FIELDS}
                    if self.ground_swing_progress_weight
                    else {}
                ),
                "state": self.pose_state(),
                "history": self.history,
                "target": self.previous_target,
                "force": self.contact_force,
            },
        }

    def restore_curriculum(self, state):
        self.pspi.load(state["pspi"])
        self.control_step = state["control_step"]
        self.node_visit_counts.copy_(state["node_visit_counts"])
        self.resume_snapshot = state["live"]

    def final_active(self):
        return self.active_index == self.sequence_counts[self.terrain_level]

    def active_contacts(self, goal, level, index):
        count = self.sequence_counts[level]
        final = index == count
        ground = self.sequence_positions[level, torch.minimum(index, count - 1)]
        return (
            torch.where(final[:, None, None], self.positions[goal], ground),
            torch.where(final[:, None, None], self.normals[goal], self.up),
        )

    def proprio_contact_frame(self, state, action, actual):
        return torch.cat(
            (proprio_frame(state, self.default, action, torch.zeros_like(action)), actual), -1
        )

    def nearest_ground_command(self, level, base_x):
        ahead = self.sequence_valid[level] & (
            self.sequence_base_x[level]
            > base_x[:, None] + self.tracker["sequence"]["nearest_ahead_m"]
        )
        # Use the last valid command at the boundary until the physical entry gate is met.
        return torch.where(ahead, self.sequence_slots, self.sequence_counts[level, None] - 1).amin(
            -1
        )

    def support(self, ground, ramp):
        return (
            ground >= self.tracker["rear_load_n"],
            ramp[:, :2] >= self.tracker["front_load_n"],
        )

    def near_wall(self, base_x, loaded_ground, loaded_front):
        supported = torch.cat((loaded_ground[:, :2] | loaded_front, loaded_ground[:, 2:]), -1)
        return (base_x >= self.near_x[self.terrain_level]) & (supported.sum(-1) >= 2)

    def classify_support(self, final, near, loaded_ground, front, safe):
        rear = loaded_ground[:, 2:].all(-1)
        near_without_load = near & ~front.any(-1)
        stage = torch.where(final, torch.where(near_without_load, 1, 2), 0)
        stage.masked_fill_(final & (front.sum(-1) == 1) & rear & safe, 3)
        stage.masked_fill_(final & front.all(-1) & rear & safe, 4)
        stage.masked_fill_((stage == 4) & (self.hold >= self.promotion_steps), 5)
        return stage

    def exploration_stage(self):
        ground, ramp = self.contact_status()
        loaded_ground, front = self.support(ground, ramp)
        near = self.near_wall(self.pose_state()[:, 0], loaded_ground, front)
        return self.classify_support(self.final_active(), near, loaded_ground, front, ~self.fall)

    def track_ground_transfer(self, feet, ground, ramp, safe):
        """Observe real airborne forward displacement followed by measured touchdown."""
        airborne = (
            (ground < 0.1) & (ramp < 0.1) & (feet[..., 2] > GO2_FOOT_RADIUS + 0.001) & safe[:, None]
        )
        entering = airborne & ~self.swing_airborne
        leaving = ~airborne & self.swing_airborne
        self.swing_start.copy_(torch.where(entering[..., None], feet, self.swing_start))
        self.swing_last.copy_(torch.where(airborne[..., None], feet, self.swing_last))
        travelled = self.swing_last[..., 0] - self.swing_start[..., 0]
        self.swing_touchdown_pending &= ~entering
        self.swing_touchdown_pending |= leaving & (travelled >= self.minimum_airborne_transfer)
        loaded = ground >= self.tracker["rear_load_n"]
        self.ground_landing |= (self.swing_touchdown_pending & loaded).any(-1) & safe
        self.swing_touchdown_pending &= ~loaded & safe[:, None]
        self.swing_airborne.copy_(airborne)

    def advance_sequence(self, feet, base_x, ground, ramp, safe):
        """Return the physical match and one-shot events while advancing two independent indices."""
        final_before = self.final_active()
        previous = self.reached_index.clone()
        level = self.terrain_level
        settings = self.tracker["sequence"]
        points = self.ground_centers[level]
        errors = (feet[:, None] - points).norm(dim=-1)
        positions_match = (errors <= settings["foot_tolerance_m"]).all(-1)
        loaded = (ground >= self.tracker["rear_load_n"]).all(-1)
        physically_matches = positions_match & loaded[:, None]
        moved = (base_x - self.start_x > settings["minimum_motion_m"]) | (
            (feet[:, :, 0] - self.start_feet[:, :, 0]).amax(-1) > settings["minimum_motion_m"]
        )
        base_pass = base_x[:, None] >= self.sequence_base_x[level] - settings["base_lag_m"]
        transfer_pass = torch.ones_like(safe)
        if self.minimum_airborne_transfer:
            self.track_ground_transfer(feet, ground, ramp, safe & ~final_before)
            transfer_pass = self.ground_landing.clone()
        reached = (
            self.sequence_valid[level]
            & physically_matches
            & (moved | self.from_pool)[:, None]
            & (safe & ~final_before)[:, None]
            & base_pass
            & (transfer_pass[:, None] | (self.sequence_slots <= previous[:, None]))
        )
        visited = torch.where(reached, self.sequence_slots, -1).amax(-1)
        valid = self.sequence_valid[level]
        active = torch.minimum(self.active_index, self.sequence_counts[level] - 1)
        self.ground_gates = torch.stack(
            (
                moved,
                (positions_match & valid).any(-1),
                loaded,
                (base_pass & valid).any(-1),
                moved | self.from_pool,
                visited > previous,
                positions_match[self.rows, active],
                base_pass[self.rows, active],
                transfer_pass,
            ),
            -1,
        )
        self.reached_index.copy_(torch.maximum(self.reached_index, visited))
        self.ground_landing &= ~(visited > previous)
        candidate = self.nearest_ground_command(level, base_x)
        if self.initial_single_foot_command:
            initial_pending = (self.active_index <= 1) & (self.reached_index < 1)
            candidate = torch.where(initial_pending, 1, candidate)
        self.active_index.copy_(torch.maximum(self.active_index, candidate))
        loaded_ground, front = self.support(ground, ramp)
        near = self.near_wall(base_x, loaded_ground, front)
        activated = (
            ~final_before & safe & near & (self.active_index == self.sequence_counts[level] - 1)
        )
        self.active_index.copy_(
            torch.where(activated, self.sequence_counts[level], self.active_index)
        )
        return visited, visited > previous, activated, near

    def classify_progress(self, visited, near, loaded_ground, front, safe):
        final = self.final_active()
        stage = self.classify_support(final, near, loaded_ground, front, safe)
        self.node.copy_(torch.where(final, 0, visited + 1))
        self.node.masked_fill_((stage == 1) & safe, self.near_node)
        self.node.masked_fill_(stage == 3, self.near_node + 1)
        self.node.masked_fill_(stage == 4, self.near_node + 2)
        self.node.masked_fill_(stage == 5, self.near_node + 3)
        # Near-wall relabeling alone conveys no new physical capability.
        progress = torch.where(stage >= 3, self.node, self.reached_index + 1)
        self.peak.copy_(torch.maximum(self.peak, progress))

    def contact_status(self):
        ramp = (self.contact_force[:, 1] * self.normals[self.goal, :1]).sum(-1)
        return self.contact_force[:, 0, :, 2], ramp

    def measure(self, *, interval_events=False, record_events=True, rows=None):
        data = (
            torch.from_numpy(self.cpu_sensors.read())
            if self.cpu_sensors is not None
            else self.env.backend.get_state_views("sensordata", device=self.device)["sensordata"]
        )
        pair = data.index_select(1, self.contact_columns).view(self.n, 2, 4, 4)
        if record_events:
            terrain = data.index_select(1, self.total_columns)
            self.substep_collision |= ((terrain - pair[..., 0].sum(-1)) > 0.5).any(-1) | (
                data[:, self.self_contact] > 0.5
            )
            audit = data.index_select(1, self.audit_cols).view(self.n, 2, len(AUDIT_GEOMS)) > 0.5
            self.head_hit |= audit[:, :, :2].any(dim=(1, 2))
            self.calf_hit |= audit[:, :, 2:].any(dim=(1, 2))
        if not interval_events:
            torque = data.index_select(1, self.torque_columns)
            if rows is None:
                self.contact_force.copy_(pair[..., 1:])
                self.torque.copy_(torque)
            else:
                self.contact_force[rows] = pair[rows, ..., 1:]
                self.torque[rows] = torque[rows]

    def reset(self, rows):
        if self.resume_snapshot is not None:
            if len(rows) != self.n:
                raise RuntimeError("Resume needs a full environment reset")
            saved = {key: value.to(self.device) for key, value in self.resume_snapshot.items()}
            for key in self._LIVE_FIELDS:
                getattr(self, key)[rows] = saved[key][rows]
            if self.minimum_airborne_transfer:
                for key in self._TRANSFER_FIELDS:
                    getattr(self, key)[rows] = saved[key][rows]
            if self.ground_swing_progress_weight:
                for key in self._SWING_REWARD_FIELDS:
                    getattr(self, key)[rows] = saved[key][rows]
            self.write_terrain(rows, self.terrain_level[rows])
            self.write_snapshot(
                rows, saved["state"], saved["history"], saved["target"], saved["force"]
            )
            self.restore_contacts[rows] = True
            return
        self.finish_episodes(rows[self.age[rows] > 0])
        ps = self.pspi
        nodes = len(ps.nodes)
        group = ps.proposed[rows]
        level = group // nodes
        from_pool = (group % nodes > 0) & (ps.count[group] > 0)
        group = torch.where(from_pool, group, level * nodes)
        self.group[rows] = group
        self.terrain_level[rows] = level
        self.write_terrain(rows, level)
        ps.resets.index_add_(0, group, torch.ones_like(group))
        goals = self.goal_start[level] + (self._rand(len(rows)) * self.goal_count[level]).long()
        state = self.default.new_zeros((len(rows), 37))
        lo, hi = self.tracker["stand_distance_m"]
        state[:, 0] = -(lo + self._rand(len(rows)) * (hi - lo))
        state[:, 1:19] = self.standing_pose[1:]
        target = self.default.expand(len(rows), 12).clone()
        history = self.history.new_zeros((len(rows), 5, 46))
        force = self.contact_force.new_zeros((len(rows), 2, 4, 3))
        active = self.nearest_ground_command(level, state[:, 0])
        if self.initial_single_foot_command:
            active.fill_(1)
        reached = torch.full_like(active, -1)
        source = from_pool.nonzero().flatten()
        if len(source):
            groups = group[source]
            slot = (self._rand(len(source)) * ps.count[groups].clamp_max(ps.capacity)).long()
            ps.validate_entries(
                groups,
                {
                    key: ps.pool[key][groups, slot]
                    for key in ("level", "node", "active_index", "reached_index")
                },
            )
            for name, dest in (
                ("state", state),
                ("history", history),
                ("target", target),
                ("force", force),
                ("goal", goals),
                ("active_index", active),
                ("reached_index", reached),
            ):
                dest[source] = ps.pool[name][groups, slot]
        if (
            len(source)
            and not (
                (goals[source] >= self.goal_start[level[source]])
                & (goals[source] < self.goal_start[level[source]] + self.goal_count[level[source]])
            ).all()
        ):
            raise RuntimeError("PSPI snapshot final goal belongs to a different slope")
        self.goal[rows] = goals
        self.active_index[rows] = active
        self.reached_index[rows] = reached
        self.restore_contacts[rows] = from_pool
        self.from_pool[rows] = from_pool
        self.write_snapshot(rows, state, history, target, force)
        self.node[rows] = group % nodes
        origin = torch.where(
            self.node[rows] > self.near_node,
            self.node[rows],
            torch.where(
                self.node[rows] == self.near_node, self.sequence_counts[level], reached + 1
            ),
        )
        self.initial_progress[rows] = origin
        self.peak[rows] = origin
        for value in (
            self.age,
            self.hold,
            self.hold_peak_steps,
            self.precise_hold,
            self.reached_precision,
            self.engaged,
            self.dual_engaged,
            self.task_success,
            self.promotion_success,
            self.timed_out,
            self.fall,
            self.substep_collision,
            self.head_hit,
            self.calf_hit,
        ):
            value[rows] = 0
        for key in self._TRANSFER_FIELDS:
            getattr(self, key)[rows] = 0
        self.ground_best_command[rows] = -1
        self.ground_best_error[rows] = 0

    def write_terrain(self, rows, level):
        if self.fixture_rows is not None:
            indices = (
                level
                if self.evaluation is None and self.pspi.fixed_level is None
                else torch.zeros_like(level)
            )
            self.fixture_rows.write(rows, self.bank, indices, self.mode[rows])

    def write_snapshot(self, rows, state, history, target, force):
        root = self.default.new_zeros((self.n, 13))
        root[:, 3] = 1
        root[rows, :7], root[rows, 7:10] = state[:, :7], state[:, 19:22]
        root[rows, 10:13] = quat_apply(state[:, 3:7], state[:, 22:25])
        joints, velocity = (self.default.new_zeros((self.n, 12)) for _ in range(2))
        joints[rows], velocity[rows] = state[:, 7:19], state[:, 25:]
        mask = torch.zeros_like(self.mode)
        mask[rows] = True
        self.env.scene["robot"].write_motion_state_tensor_to_sim(
            root_state=root, position=joints, velocity=velocity, reset_mask=mask
        )
        self.history[rows] = history
        self.previous_target[rows] = target
        self.executed_action[rows] = self.targets.encode(target)
        self.action[rows] = self.executed_action[rows]
        self.saved_force[rows] = force
        self.needs_restore[rows] = True

    def refresh_contacts_on_reset(self):
        rows = self.needs_restore.nonzero().flatten()
        self.env._control.index_copy_(
            0, rows, self.previous_target[rows].index_select(1, self.actuator_order)
        )
        self.measure(record_events=False, rows=rows)
        restored = rows[self.restore_contacts[rows]]
        self.contact_force[restored] = self.saved_force[restored]
        state = self.pose_state()
        self.previous_ground_gap[rows] = (
            self.near_x[self.terrain_level[rows]] - state[rows, 0]
        ).clamp_min(0)
        reset_feet = go2_feet_world(state[rows])[0]
        self.previous_ground_feet[rows] = reset_feet
        if self.resume_snapshot is None:
            self.start_x[rows] = state[rows, 0]
            self.start_feet[rows] = reset_feet
            standing = rows[~self.restore_contacts[rows]]
            if self.tracker.get("reset_contact_geometry", False):
                # The selected normal standing pose is on horizontal ground.
                # Until a real physics step, contact forces are unavailable.
                feet = self.start_feet[standing]
                gap = feet[..., 2] - GO2_FOOT_RADIUS
                actual = (gap >= -0.005) & (gap <= 0.003) & (feet[..., 0] < 0)
                self.contact_force[standing] = 0
            else:
                ground, ramp = self.contact_status()
                actual = (ground[standing] > 0.1) | (ramp[standing] > 0.1)
            frame = self.proprio_contact_frame(
                state[standing],
                self.executed_action[standing],
                actual,
            )
            self.history[standing] = frame[:, None].expand(-1, 5, -1)
        else:
            self.env.set_episode_length_buf(self.age)
            self.resume_snapshot = None
        self.needs_restore.zero_()

    def prepare_action(self, actions):
        self.action.copy_(actions)
        raw = self.default + self.targets.scale * actions
        target = self.targets.decode(actions)
        self.clipped.copy_(raw != target)
        self.target_change.copy_(target - self.previous_target)
        self.previous_target.copy_(target)
        self.executed_action.copy_(self.targets.encode(target))
        for field in (self.substep_collision, self.head_hit, self.calf_hit):
            field.zero_()

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        quat = state[:, 3:7]
        feet, _ = go2_feet_world(state)
        positions, normals = self.active_contacts(self.goal, self.terrain_level, self.active_index)
        centers = positions + GO2_FOOT_RADIUS * normals
        forces = rotate_inverse(quat, self.contact_force.flatten(1, 2)).flatten(1) / 100
        time_left = (1 - self.age.float() / self.env.max_episode_length).clamp(0, 1)
        history = torch.cat(
            (flatten_history(self.history[..., :42]), self.history[..., 42:].flatten(1)), -1
        )
        return (
            history,
            quat_apply_inverse(quat, state[:, 19:22]),
            rotate_inverse(quat, feet - state[:, None, :3]).flatten(1),
            rotate_inverse(quat, centers - state[:, None, :3]).flatten(1),
            rotate_inverse(quat, normals).flatten(1),
            torch.cat((forces, time_left[:, None]), dim=-1),
        )

    def fallen(self):
        self.measure()
        state = self.pose_state()
        final = self.final_active()
        goal, normal = self.active_contacts(self.goal, self.terrain_level, self.active_index)
        feet, velocity = go2_feet_world(state)
        distance = (feet - GO2_FOOT_RADIUS * normal - goal).norm(dim=-1)
        final_dist = (
            feet - GO2_FOOT_RADIUS * self.normals[self.goal] - self.positions[self.goal]
        ).norm(dim=-1)
        self.final_error.copy_(final_dist)
        ground, ramp = self.contact_status()
        upright = 1 - 2 * state[:, 4:6].square().sum(-1)
        self.fall.copy_((state[:, 2] < 0.17) | (upright < math.cos(math.radians(105))))
        safe = ~(self.fall | self.substep_collision)
        self.ended_collision.copy_(self.substep_collision)
        axis = torch.where((ramp > 0.1)[..., None], self.normals[self.goal, :1], self.up)
        slip = (velocity - (velocity * axis).sum(-1, keepdim=True) * axis).norm(dim=-1)
        actual = (ground > 0.1) | (ramp > 0.1)
        mean_slip = (slip * actual).sum(-1) / actual.sum(-1).clamp_min(1)
        loaded_ground, first = self.support(ground, ramp)
        rear = loaded_ground[:, 2:]
        correct = torch.where(final[:, None], torch.cat((first, rear), -1), loaded_ground)
        dual_support = final & first.all(-1) & rear.all(-1)
        self.step_dual.copy_(dual_support & safe)
        self.step_slip.copy_(slip.amax(-1))
        self.step_target_jump.copy_(self.target_change.abs().mean(-1))
        exact = (final_dist <= self.tracker["position_tolerance_m"]).all(-1)
        stable = (
            dual_support
            & safe
            & (slip.amax(-1) < self.tracker["slip_mps"])
            & (state[:, 19:22].norm(dim=-1) < self.tracker["base_speed_mps"])
            & (state[:, 22:25].norm(dim=-1) < self.tracker["angular_speed_rad_s"])
        )
        self.engaged |= first.any(-1) & safe & final
        self.dual_engaged |= dual_support & safe
        self.hold.copy_((self.hold + 1) * stable)
        self.hold_peak_steps.copy_(torch.maximum(self.hold, self.hold_peak_steps))
        self.promotion_success |= (self.terrain_level < len(SLOPES) - 1) & (
            self.hold >= self.promotion_steps
        )
        new_success = (self.hold >= self.hold_steps) & ~self.task_success
        self.task_success |= new_success
        self.precise_hold.copy_((self.precise_hold + 1) * stable * exact)
        self.reached_precision |= self.precise_hold >= self.hold_steps
        self.current_state.copy_(state)
        self.age += 1
        horizon = self.age >= self.env.max_episode_length
        achieved = torch.where(
            self.terrain_level == len(SLOPES) - 1, self.task_success, self.promotion_success
        )
        self.timed_out.copy_(horizon & safe & ~achieved)
        done = ~safe | horizon
        target_joints = self.references[self.goal, 7:]
        joint_error = (state[:, 7:19] - target_joints).square().mean(-1)
        speed = state[:, 19:22].norm(dim=-1)
        spin = state[:, 22:25].norm(dim=-1)
        quality = (
            -(slip.amax(-1) / self.tracker["slip_mps"]).square()
            - (speed / self.tracker["base_speed_mps"]).square()
            - (spin / self.tracker["angular_speed_rad_s"]).square()
        ).exp()
        quality *= 0.5 + 0.5 * (self.hold.float() * self.dt).clamp(0, 1)
        q = state[:, 7:19]
        limits = (self.soft[:, 0] - q).clamp_min(0) + (q - self.soft[:, 1]).clamp_min(0)
        w = self.tracker["rewards"]
        task_terms = contact_rewards(distance, correct, final, quality, joint_error, w)
        if self.ground_swing_progress_weight:
            old_error = (self.previous_ground_feet[..., :2] - goal[..., :2]).norm(dim=-1)
            new_error = (feet[..., :2] - goal[..., :2]).norm(dim=-1)
            changed = self.ground_best_command != self.active_index
            best = torch.where(changed[:, None], old_error, self.ground_best_error)
            best = torch.minimum(best, old_error)
            foot_progress = (best - new_error).clamp(0, 0.65 * self.dt)
            airborne = (ground < 0.1) & (ramp < 0.1) & (feet[..., 2] > GO2_FOOT_RADIUS + 0.001)
            # Count a new best approach to the same command only during measured swing.
            # Loaded motion updates the best distance without receiving reward, and
            # repeated back-and-forth motion cannot earn progress again.
            swing_progress = foot_progress * (self.swing_airborne & airborne)
            self.ground_best_error.copy_(torch.minimum(best, new_error))
            self.ground_best_command.copy_(self.active_index)
            self.previous_ground_feet.copy_(feet)
        commanded = self.active_index.clone()
        prev_reached = self.reached_index.clone()
        visited, new_visit, new_final, near = self.advance_sequence(
            feet, state[:, 0], ground, ramp, safe
        )
        groups = self.terrain_level * len(self.pspi.nodes) + (visited + 1)
        self.node_visit_counts.index_add_(0, groups, new_visit.long())
        terms = torch.stack(
            (
                *(value * safe * self.dt for value in task_terms),
                w["local_success"] * new_visit,
                w["final_activation"] * new_final,
                w["success"] * new_success,
                -w["action_rate"] * self.target_change.square().mean(-1) * self.dt,
                -w["power"] * (self.torque * state[:, 25:]).abs().sum(-1) * self.dt,
                -w["limits"] * limits.sum(-1) * self.dt,
                -w["slip"] * mean_slip * self.dt,
                -w["safety"] * ~safe,
                -w["timeout"] * self.timed_out,
            ),
            dim=-1,
        )
        if self.ground_progress_weight:
            ground_gap = (self.near_x[self.terrain_level] - state[:, 0]).clamp_min(0)
            progress = (self.previous_ground_gap - ground_gap).clamp(
                -0.65 * self.dt, 0.65 * self.dt
            )
            self.previous_ground_gap.copy_(ground_gap)
            terms = torch.cat(
                (terms, (self.ground_progress_weight * progress * ~final * safe)[:, None]), -1
            )
        if self.ground_swing_progress_weight:
            terms = torch.cat(
                (
                    terms,
                    (self.ground_swing_progress_weight * swing_progress.mean(-1) * ~final * safe)[
                        :, None
                    ],
                ),
                -1,
            )
        self.stage_reward.copy_(terms.sum(-1))
        if self.evaluation is not None:
            self.last_reward_terms = terms
        self.reward_sums.index_add_(0, self.group, terms)
        self.window_steps_by_group.index_add_(0, self.group, torch.ones_like(self.group))
        forward = state[:, 0] - self.start_x
        self.step_sums.index_add_(
            0,
            self.group,
            torch.stack(
                (
                    distance.mean(-1),
                    distance[:, :2].mean(-1),
                    distance[:, 2:].mean(-1),
                    forward,
                    self.clipped.float().mean(-1),
                    self.target_change.abs().mean(-1),
                    commanded,
                    prev_reached,
                    final,
                ),
                dim=-1,
            ),
        )
        self.classify_progress(visited, near, loaded_ground, first, safe)
        if self.evaluation is not None:
            self.terminal_goal.copy_(self.goal)
            self.terminal_active.copy_(self.active_index)
            self.terminal_reached.copy_(self.reached_index)
            self.terminal_hold.copy_(self.hold)
            self.terminal_node.copy_(self.node)
            self.terminal_contact.copy_(actual)
        frame = self.proprio_contact_frame(state, self.executed_action, actual)
        self.history.copy_(torch.cat((self.history[:, 1:], frame[:, None]), dim=1))
        self.control_step += 1
        if self.evaluation is None:
            valid = (
                ~done
                & (self.node > 0)
                & (self.age >= self.tracker["pspi"]["min_age_steps"])
                & (self.age < self.env.max_episode_length - 8)
                & (actual.sum(-1) >= 2)
                & (state[:, 19:22].norm(dim=-1) < 1.5)
                & (state[:, 22:25].norm(dim=-1) < 4)
            )
            capture = torch.zeros_like(valid)
            if self.control_step % 8 == 0:
                capture = self.pspi.capture(
                    self.terrain_level,
                    self.node,
                    valid,
                    {
                        "state": state,
                        "history": self.history,
                        "target": self.previous_target,
                        "force": self.contact_force,
                        "goal": self.goal,
                        "active_index": self.active_index,
                        "reached_index": self.reached_index,
                        "level": self.terrain_level,
                        "node": self.node,
                    },
                    self.update,
                )
            ground_mask = ~final
            moved_feet = (feet - self.start_feet).norm(dim=-1).amax(-1)
            lifted = (feet[..., 2] - self.start_feet[..., 2]).amax(-1) > 0.02
            progress = (self.start_feet - (goal + GO2_FOOT_RADIUS * normal)).norm(dim=-1) - distance
            gates = self.ground_gates
            diagnostic = torch.cat(
                (
                    torch.stack(
                        (
                            gates[:, 0],
                            lifted,
                            moved_feet,
                            progress.amax(-1),
                            gates[:, 1],
                            gates[:, 2],
                            gates[:, 3],
                            gates[:, 4],
                            gates[:, 5],
                            valid & (self.node < self.near_node),
                            capture,
                            gates[:, 6],
                            gates[:, 7],
                            gates[:, 8],
                        ),
                        -1,
                    ),
                    distance,
                ),
                -1,
            )
            self.ground_sums.index_add_(0, self.group, diagnostic * ground_mask[:, None])
            self.ground_steps.index_add_(0, self.group, ground_mask.long())
        return done

    def compute_reward(self):
        return self.stage_reward

    def finish_episodes(self, rows):
        if self.evaluation is not None:
            rows = rows[self.episode_count[rows] == 0]
        if not len(rows):
            return
        safe = ~(self.fall[rows] | self.ended_collision[rows])
        tallies = torch.stack(
            (
                torch.ones_like(rows),
                self.task_success[rows],
                torch.where(
                    self.group[rows] % len(self.pspi.nodes) == len(self.pspi.nodes) - 1,
                    self.task_success[rows],
                    self.peak[rows] > self.initial_progress[rows],
                ),
                self.engaged[rows],
                self.dual_engaged[rows],
                self.hold_peak_steps[rows] >= round(1 / self.dt),
                self.hold_peak_steps[rows] >= round(2 / self.dt),
                self.promotion_success[rows] | (self.hold_peak_steps[rows] >= self.promotion_steps),
                self.task_success[rows],
                self.ended_collision[rows],
                self.head_hit[rows],
                self.calf_hit[rows],
                self.fall[rows],
                self.timed_out[rows],
                self.hold_peak_steps[rows] * self.dt,
                self.reached_precision[rows],
                self.final_active()[rows],
                self.reached_index[rows],
                self.final_error[rows].mean(-1),
                *self.final_error[rows].unbind(-1),
                self.hold[rows] > 0,
                (self.hold_peak_steps[rows] >= self.promotion_steps) & safe,
                self.task_success[rows] & safe,
                self.reached_precision[rows] & safe,
            ),
            dim=-1,
        ).float()
        self.window_episode_age.index_add_(0, self.group[rows], self.age[rows])
        self.last_episode[rows] = tallies
        self.episode_count[rows] += 1
        self.pspi.window.index_add_(0, self.group[rows], tallies)

    def climbing_metrics(self):
        ps = self.pspi
        window = ps.process(self.update + 1)
        ps.steps += self.window_steps_by_group
        steps, sums, rewards = (
            value.tolist()
            for value in (self.window_steps_by_group, self.step_sums, self.reward_sums)
        )
        sizes, proposed, totals, visits, resets = (
            ps.count.clamp_max(ps.capacity).tolist(),
            ps.proposed.bincount(minlength=ps.groups).tolist(),
            ps.totals.tolist(),
            ps.first_visit.tolist(),
            ps.resets.tolist(),
        )
        ages = self.window_episode_age.tolist()
        ground_sums = self.ground_sums.tolist()
        ground_steps = self.ground_steps.tolist()
        self.window_episode_age.zero_()
        self.ground_sums.zero_()
        self.ground_steps.zero_()
        self.window_steps_by_group.zero_()
        self.step_sums.zero_()
        self.reward_sums.zero_()
        result = {
            "course/level": ps.frontier,
            "course/slope": SLOPES[ps.frontier],
            "course/current_slope": SLOPES[ps.frontier],
        }
        result.update({f"course/{key}": value for key, value in ps.evaluation.items()})
        result["course/promotion_triggered"] = int(
            ps.evaluation.get("evaluation_update") == self.update + 1
            and ps.evaluation.get("promoted_to", 0) > 0
        )
        ground_visits = self.node_visit_counts.tolist()
        count = max(sum(steps), 1)
        for i in range(ps.groups):
            if not any((steps[i], proposed[i], sizes[i], window[i, 0], ground_visits[i])):
                continue
            prefix = f"{SLOPES[i // len(ps.nodes)]}deg/{ps.nodes[i % len(ps.nodes)]}"
            result.update(
                {f"{prefix}/{k}": float(v) for k, v in zip(OUTCOMES, window[i], strict=True)}
            )
            result[f"{prefix}/episode/length_seconds"] = float(
                ages[i] * self.dt / max(window[i, 0], 1)
            )
            if ground_steps[i]:
                result.update(
                    {
                        f"{prefix}/ground/{name}": value / ground_steps[i]
                        for name, value in zip(
                            self.ground_diagnostic_names, ground_sums[i], strict=True
                        )
                    }
                )
            result.update(
                {
                    f"{prefix}/{k}": v / max(steps[i], 1)
                    for k, v in zip(STEP_METRICS, sums[i], strict=True)
                }
            )
            result.update(
                {
                    f"{prefix}/reward/{k}": v / max(steps[i], 1)
                    for k, v in zip(self.reward_names, rewards[i], strict=True)
                }
            )
            result.update(
                {
                    f"{prefix}/steps": steps[i],
                    f"{prefix}/step_share": steps[i] / count,
                    f"{prefix}/reset_count": resets[i],
                    f"{prefix}/pool_size": sizes[i],
                    f"{prefix}/pool_capacity": ps.capacity,
                    f"{prefix}/physical_visits": ground_visits[i],
                    f"{prefix}/safe_success_rate": float(
                        totals[i][
                            OUTCOMES.index(
                                "safe_stable5"
                                if i // len(ps.nodes) == len(SLOPES) - 1
                                else "safe_stable3"
                            )
                        ]
                        / max(totals[i][0], 1)
                    ),
                    f"{prefix}/allocated_worlds": proposed[i],
                    f"{prefix}/first_visit_update": visits[i],
                    f"{prefix}/success_rate": float(totals[i][1] / max(totals[i][0], 1)),
                    f"{prefix}/advance_rate": float(totals[i][2] / max(totals[i][0], 1)),
                    f"{prefix}/recent_failure": float(1 - ps.recent[i, 0]),
                    f"{prefix}/recent_advance": float(ps.recent[i, 1]),
                }
            )
        for level, slope in enumerate(SLOPES):
            first = level * len(ps.nodes)
            stop = first + len(ps.nodes)
            result[f"course/{slope}deg/allocated_worlds"] = sum(proposed[first:stop])
            result[f"course/{slope}deg/actual_step_share"] = sum(steps[first:stop]) / count
        return result
