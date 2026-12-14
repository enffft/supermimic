"""Reference-free, assisted physical ball collection for the recurrent Student."""

from pathlib import Path

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, reference_joints
from supermimic.sugarv2.ball_teacher import (
    ASSIST_OPENING_M,
    BALL,
    BALL_VEL,
    CONTACT,
    QD,
    TCP,
    WHEELS,
    Q,
    assisted_release,
)
from supermimic.sugarv2.dynamic_actions import install_limits, motor_coordinates
from supermimic.sugarv2.dynamic_control import jaw_slide
from supermimic.sugarv2.dynamic_execution import ExecutionSpec
from supermimic.sugarv2.dynamic_priors import control_fingerprint
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    ASSIST_OPEN,
    GATE_SIZE,
    HOLD,
    LOST,
    MAX_BALLS,
    PLACE,
    PLACED,
    RELEASED,
    ROOT,
    SETTLE,
    TASK,
    TCP_VEL,
    WAIT,
    fall_metrics,
)
from supermimic.sugarv2.dynamic_wheels import (
    LEG_INDICES,
    WHEEL_LINKS,
    wheel_contact_kinematics,
    wheel_tread,
)
from supermimic.sugarv2.interaction_reference import DT, GRASP, Clip, Target, build_scene
from supermimic.sugarv2.interaction_unilab import Lane


def scene_geometry(record):
    scene = record["scene"]
    return (
        scene["basket_pose"],
        scene["floor_height"],
        scene["basket_inner_size"],
        scene["basket_height"],
        scene["basket_thickness"],
        scene["balls"][0]["radius"],
        scene["ball_mass"],
        record["grasp_center_tool_m"],
    )


class SceneLayouts:
    def __init__(self, records, spec):
        self.signature = scene_geometry(records[0])
        if any(scene_geometry(record) != self.signature for record in records):
            raise ValueError("Batch scenes must share the same basket, floor and TCP geometry")
        basket, floor, inner, height, _, self.radius, _, _ = self.signature
        self.basket = torch.tensor(basket[:3])
        self.half = torch.tensor(inner) / 2
        self.rim = basket[2] + height
        self.parking = torch.tensor(
            [[100.0 + i, -100.0, floor + self.radius] for i in range(MAX_BALLS)]
        )
        self.scene = self.parking.repeat(len(records), 1, 1)
        self.order = torch.zeros(len(records), MAX_BALLS, dtype=torch.long)
        self.ball_count = torch.empty(len(records), dtype=torch.long)
        for i, record in enumerate(records):
            scene = record["scene"]
            balls, order = scene["balls"], scene["task_order"]
            n = len(balls)
            if (
                [ball["id"] for ball in balls] != list(range(n))
                or sorted(order) != list(range(n))
                or not 1 <= n <= MAX_BALLS
            ):
                raise ValueError(f"Invalid ball IDs or target order for {record['id']}")
            self.scene[i, :n] = torch.tensor([ball["position"] for ball in balls])
            self.order[i, :n] = torch.tensor(order)
            self.ball_count[i] = n
        self.execution_spec = spec

    def target(self, reference, gate):
        return self.order[reference, gate[:, TASK]]

    def wheel_contact(self, state):
        return wheel_contact_kinematics(
            state[..., ROOT],
            state[..., Q][..., LEG_INDICES],
            state[..., QD][..., LEG_INDICES],
            self.tread,
            self.signature[1],
        )


def read_birth(path):
    """The archive supplies only the robot spawn and initial ball layout."""
    with np.load(path / "episode.npz", allow_pickle=False) as data:
        root = np.concatenate(
            [data[key][0] for key in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel")]
        )
        q, qd = reference_joints(data, slice(0, 1), 1)
        qd[:, -2:] = data["gripper_qd"][0]
    return root, q[0], qd[0]


class StudentLane(Lane):
    def __init__(self, paths, records, metadata, spec, output, cpus):
        self.bank = bank = SceneLayouts(records, spec)
        scene = {
            **records[0]["scene"],
            "balls": [
                {"id": i, "position": position.tolist(), "radius": bank.radius}
                for i, position in enumerate(bank.parking)
            ],
        }
        targets = tuple(
            Target(
                f"ball_{i}",
                f"ball_{i}",
                GRASP,
                0,
                0,
                0,
                np.zeros(3),
                position.numpy(),
                np.zeros(7),
                radius=bank.radius,
            )
            for i, position in enumerate(bank.parking)
        )
        births = [
            np.stack(items) for items in zip(*(read_birth(path) for path in paths), strict=True)
        ]
        root, joint, velocity = (value[:1].copy() for value in births)
        # Lane uses only the geometry and actuator adapter in this subclass.
        clip = Clip(
            "student",
            paths[0],
            scene,
            root,
            joint,
            velocity,
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.zeros(1),
            np.zeros(1, dtype=np.int64),
            np.zeros((1, MAX_BALLS)),
            targets,
            np.zeros(3),
        )
        wheels = tuple(
            (f"wheel_ground_{i}", f"robot/{link}_collision", "terrain")
            for i, link in enumerate(WHEEL_LINKS)
        )
        basket = tuple((f"robot_basket_{i}", f"basket_{i}") for i in range(5))
        build_scene(
            clip,
            Path(metadata["source_scene"]),
            output,
            assist_constraints=True,
            contact_sensors=wheels,
            basket_collision_sensors=basket,
        )
        drives = metadata["action_definition"]
        super().__init__(
            clip,
            output,
            len(paths),
            cpus,
            *motor_coordinates(drives),
            torch.Generator().manual_seed(0),
            assist=True,
            evaluation=True,
            tcp_offset=bank.signature[-1],
            independent_references=True,
            extra_sensors=tuple(name for name, *_ in (*wheels, *basket)),
        )
        try:
            if (
                self.model.neq != MAX_BALLS
                or control_fingerprint(self.model, drives) != metadata["control"]
            ):
                raise ValueError("Student replay scene changed the MuJoCo control contract")
            compiled = ExecutionSpec.from_model(drives, self.model)
            for key in (
                "motor_center",
                "motor_scale",
                "motor_low",
                "motor_high",
                "kp",
                "torque_bound",
            ):
                if not torch.equal(getattr(spec, key), getattr(compiled, key)):
                    raise ValueError(
                        f"Student checkpoint has incompatible execution coordinates for {key}"
                    )
            install_limits(self, drives)
            bank.tread = wheel_tread(self.model).float()
            joints = [self.model.joint(f"ball_{i}") for i in range(MAX_BALLS)]
            self.ball_q = torch.tensor([j.qposadr.item() for j in joints])[:, None] + torch.arange(
                3
            )
            self.ball_v = torch.tensor([j.dofadr.item() for j in joints])[:, None] + torch.arange(3)
            self.hold_ids = torch.tensor(
                [self.model.equality(f"hold_{i}").id for i in range(MAX_BALLS)]
            )
            self.reference = self.rows
            self.gate = torch.zeros(self.count, GATE_SIZE, dtype=torch.long)
            self.assist_step = torch.zeros(self.count, 4, dtype=torch.bool)
            self.tool_velocity = torch.zeros(self.count, 3)
            self.end_reason = torch.zeros(self.count, dtype=torch.long)
            self.birth = tuple(torch.from_numpy(value).float() for value in births)
            self.reset_to_birth()
        except BaseException:
            self.close()
            raise

    def reset_to_birth(self):
        root, joint, velocity = self.birth
        qpos, qvel = self.roots.clone(), self.angular_zero.clone()
        qpos[:, :7], qvel[:, :3] = root[:, :7], root[:, 7:10]
        qvel[:, 3:6] = quat_apply_inverse(root[:, 3:7], root[:, 10:13])
        qpos[:, self.robot_q], qvel[:, self.robot_v] = joint, velocity
        qpos[:, self.ball_q] = self.bank.scene
        for value in (
            self.gate,
            self.assist_step,
            self.tool_velocity,
            self.end_reason,
            self.elapsed,
            self.last,
        ):
            value.zero_()
        self.eq_active.zero_()
        self.backend.set_state_tensor(self.rows, qpos, qvel)
        self.refresh()

    @property
    def wheel_ground_contacts(self):
        return self.extra_sensor_values[:, :4] > 0

    @property
    def robot_basket_contact(self):
        return (self.extra_sensor_values[:, 4:] > 0).any(-1)

    def state(self, ball=None):
        if ball is None:
            ball = self.bank.target(self.rows, self.gate)
        joints = self.qpos[:, self.robot_q]
        joints[:, list(WHEELS)] = 0.0
        q = self.qpos[:, 3:7]
        return torch.cat(
            (
                self.qpos[:, :7],
                self.qvel[:, :3],
                quat_apply(q, self.qvel[:, 3:6]),
                joints,
                self.qvel[:, self.robot_v],
                self.tcp,
                self.qpos[self.rows[:, None], self.ball_q[ball]],
                self.qvel[self.rows[:, None], self.ball_v[ball]],
                (self.normal[self.rows, ball] > 0.05).float(),
                self.tool_q,
                self.tool_velocity,
            ),
            dim=-1,
        )

    def _in_opening(self, position):
        return (
            (position[..., :2] - self.bank.basket[:2]).abs() + self.bank.radius <= self.bank.half
        ).all(-1)

    def _settled(self, position, velocity, support):
        _, _, _, _, thickness, radius, _, _ = self.bank.signature
        return (
            self._in_opening(position)
            & (position[..., 2] + radius <= self.bank.rim)
            & (position[..., 2] >= self.bank.basket[2] + thickness)
            & (velocity.norm(dim=-1) < 0.08)
            & support
        )

    def step(self, action):
        bank, gate, rows = self.bank, self.gate, self.rows
        ball = bank.target(rows, gate)
        position = self.qpos[rows[:, None], self.ball_q[ball]]
        self.apply_action(action)
        jaw = jaw_slide(action[:, -1])
        over_rim = self._in_opening(position) & (position[:, 2] - bank.radius > bank.rim)
        count, dropped, released_now = assisted_release(
            gate[:, ASSIST_OPEN], gate[:, ASSIST_ACTIVE].bool(), jaw, over_rim
        )
        active = gate[:, ASSIST_ACTIVE].bool() & ~(dropped | released_now)
        self.assist_step[:, 1] = active
        self.assist_step[:, 2] = released_now
        self.assist_step[:, 3] = dropped
        self.eq_active.zero_()
        self.eq_active[rows, self.hold_ids[ball]] = active
        tcp = self.tcp
        self.io.write_control(self.controls)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        self.tool_velocity = (self.tcp - tcp) / DT
        self.elapsed += 1

        state = self.state(ball)
        center, velocity = state[:, BALL], state[:, BALL_VEL]
        distance = (center - state[:, TCP]).norm(dim=-1)
        contacts = state[:, CONTACT].bool()
        phys_held = (
            contacts.all(-1)
            & (distance < 0.045)
            & ((velocity - state[:, TCP_VEL]).norm(dim=-1) < 0.35)
        )
        held = phys_held | active
        hold = torch.where(held, gate[:, HOLD] + 1, 0).clamp_max(GRASP_HOLD_FRAMES)
        stable = (hold >= GRASP_HOLD_FRAMES) & (center[:, 2] - bank.scene[rows, ball, 2] >= 0.035)
        place = gate[:, PLACE].bool() | stable
        grasp = place & ~gate[:, PLACE].bool()
        physical_release = (
            place
            & ~active
            & (jaw > 0.018)
            & self._in_opening(center)
            & ~contacts.any(-1)
            & (center[:, 2] + bank.radius >= bank.rim)
        )
        released = gate[:, RELEASED].bool() | released_now | physical_release
        lost = torch.where(place & ~held & ~released, gate[:, LOST] + 1, 0)
        inside = (
            released
            & ~contacts.any(-1)
            & self._settled(center, velocity, self.basket_support[rows, ball])
        )
        settle = torch.where(inside, gate[:, SETTLE] + 1, 0).clamp_max(GRASP_HOLD_FRAMES)
        settled = settle >= GRASP_HOLD_FRAMES
        placed = settled & ~gate[:, PLACED].bool()
        outside = ((state[:, TCP][:, :2] - bank.basket[:2]).abs() >= bank.half + 0.04).any(-1)
        retreat = (outside | (state[:, TCP][:, 2] > bank.rim + 0.12)) & (distance > 0.12)
        height, tilt = fall_metrics(state, self.floor)
        fall = (height < 0.0) | (tilt > 0.0)
        last = gate[:, TASK] + 1 == bank.ball_count
        enabled = torch.arange(MAX_BALLS) < bank.ball_count[:, None]
        retained = self._settled(
            self.qpos[:, self.ball_q], self.qvel[:, self.ball_v], self.basket_support
        )
        ready = settled & retreat & ~fall & ~dropped
        success = last & ready & (retained | ~enabled).all(-1)
        done = fall | dropped | (lost >= 3) | (last & ready)
        switch = ~last & ready & ~done

        engage = grasp & (jaw < ASSIST_OPENING_M) & ~done
        ix = rows[engage]
        self.eq_data[ix, self.hold_ids[ball[ix]], :3] = quat_apply_inverse(
            self.tool_q[ix], center[ix] - self.tool[ix]
        ).to(self.eq_data.dtype)
        self.eq_data[ix, self.hold_ids[ball[ix]], 3:6] = 0.0
        self.assist_step[:, 0] = engage
        next_gate = torch.stack(
            (
                place,
                hold,
                gate[:, WAIT],
                lost,
                released,
                settle,
                gate[:, TASK],
                gate[:, PLACED].bool() | placed,
                count,
                active | engage,
            ),
            dim=-1,
        )
        self.gate = torch.where(switch[:, None], 0, next_gate)
        self.gate[:, TASK] = next_gate[:, TASK] + switch.long()
        self.end_reason = torch.where(
            fall,
            8,
            torch.where(
                dropped,
                5,
                torch.where(lost >= 3, 4, torch.where(success, 6, torch.where(done, 7, 0))),
            ),
        )
        return (
            state,
            self.elapsed,
            done,
            switch,
            (fall, grasp, stable, placed, success),
            torch.zeros_like(done),
        )
