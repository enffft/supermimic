"""Physical #1049 reward adapted to the current sequential ball task."""

from typing import NamedTuple

import torch

from supermimic.sugarv2.ball_teacher import (
    BALL, BALL_VEL, CONTACT, DROP_REWARD, Q, QD, TCP, carry_terms, regularize,
)
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE, JOINTS, LIFT, LOST, PLACE, REF_TCP, RELEASE, RELEASED,
    ROOT, SETTLE, TASK, TCP_VEL, VELOCITIES,
)
from supermimic.sugarv2.dynamic_wheels import wheel_position_fk, wheel_soft_contact
from supermimic.sugarv2.interaction_reference import DT

REWARD_CONTRACT = "historical_teacher_physical_multiball"


class RewardContext(NamedTuple):
    gate: torch.Tensor
    connected: torch.Tensor
    assist_drop: torch.Tensor
    collision: torch.Tensor
    cleared: torch.Tensor
    touched: torch.Tensor


class PhysicalTeacherReward:
    def __init__(self, lane, config):
        self.lane, self.bank, self.config = lane, lane.bank, config
        self.cleared = torch.zeros(lane.count, dtype=torch.bool)
        self.touched_basket = self.cleared.clone()
        self.joints = torch.cat((self.bank.positions, torch.arange(Q.stop - Q.start - 2, Q.stop - Q.start)))

    def reset(self, rows):
        self.cleared[rows] = False
        self.touched_basket[rows] = False

    def grip(self, state, assisted):
        both = (state[:, CONTACT] > .5).all(-1)
        near = (state[:, BALL] - state[:, TCP]).norm(dim=-1) < .045
        slow = (state[:, BALL_VEL] - state[:, TCP_VEL]).norm(dim=-1) < .35
        return (both | assisted) & near & slow

    def __call__(self, previous, state, clip, frame, gate, action, last, events, done, switch,
                 *, stationary=None):
        lane = self.lane
        context = RewardContext(lane.gate, lane.assist_step[:, 1], lane.assist_step[:, 3],
                                lane.robot_basket_contact, self.cleared, self.touched_basket)
        reward, parts, cleared, touched = self.evaluate(
            previous, state, clip, frame, gate, action, last, events, done, switch, context,
            stationary=stationary,
        )
        self.cleared.copy_(cleared)
        self.touched_basket.copy_(touched)
        return reward, parts

    def evaluate(self, previous, state, clip, frame, gate, action, last, events, done, switch,
                 context, *, stationary=None):
        bank, cfg = self.bank, self.config
        task = gate[:, TASK]
        marks = bank.events[clip, task]
        ref = bank.at(clip, frame, stationary=stationary)
        root = ref[:, ROOT]
        pose = (state[:, 3:7] * root[:, 3:7]).sum(-1).square().clamp_max(1.)
        q = ((state[:, Q] - ref[:, JOINTS]) / bank.q_scale)[:, self.joints]
        tcp_gap = (state[:, TCP] - state[:, BALL]).square().sum(-1)
        ball = state[:, BALL]
        lifted = ball[:, 2] - bank.scene[clip, bank.order[clip, task], 2]
        # Assistance starts after a measured grasp. Require the measured ball
        # to remain close to the TCP and move with it even while held by CONNECT.
        grip = self.grip(state, context.connected)
        held = grip & (lifted > .05)
        previous_held = self.grip(previous, gate[:, ASSIST_ACTIVE].bool()) & (
            previous[:, BALL][:, 2] > bank.scene[clip, bank.order[clip, task], 2] + .05)
        over_opening = ((ball[:, :2] - bank.basket[:2]).abs() + bank.radius <= bank.half).all(-1)
        fall, grasp, _, placed, _ = events
        released = gate[:, RELEASED].bool() | (~switch & context.gate[:, RELEASED].bool())
        at_rim = (gate[:, PLACE].bool() | grasp) & held & over_opening & (ball[:, 2] - bank.radius > bank.rim)
        rim_event = at_rim & ~context.cleared
        cleared = context.cleared | at_rim
        collision = context.collision
        touched = context.touched | collision

        required = (frame >= marks[:, LIFT]) & ~released & ((frame < marks[:, RELEASE]) | ~cleared)
        # Signed progress of the physical ball toward the active placement goal.
        target = bank.release_points[clip, task, :2]
        displacement = (previous[:, BALL][:, :2] - target).norm(dim=-1) - (ball[:, :2] - target).norm(dim=-1)
        _, weight, progress = carry_terms(displacement, held.float(), previous_held.float(), required.float(), DT)
        settle = released & (switch | (context.gate[:, SETTLE] > 0)) & cleared & ~touched
        legal_placement = placed & settle
        # The jaw can release the constraint outside the opening before the
        # physical lost-contact counter reaches its terminal threshold.
        drop = done & ~switch & ((context.gate[:, LOST] >= 3) | context.assist_drop)
        wheels, clearance, lateral = bank.wheel_contact(state)
        wheel_target = wheel_position_fk(ref[:, JOINTS][:, bank.legs], coefficients=bank.wheel_coefficients)
        slip_contact = wheel_soft_contact(clearance, cfg.wheel_contact_height_m,
                                         cfg.wheel_contact_softness_m)
        tracking = dict(
            base_position=torch.exp(-(state[:, :3] - root[:, :3]).square().sum(-1) / .24**2),
            base_orientation=.6 * torch.exp(-(1. - pose) / .045),
            joints=.5 * torch.exp(-q.square().sum(-1) / (24 * .32**2)),
            tcp=1.2 * torch.exp(-(state[:, TCP] - ref[:, REF_TCP][:, :3]).square().sum(-1) / .09**2),
            linear_velocity=.7 * torch.exp(-(state[:, 7:10] - root[:, 7:10]).square().sum(-1) / .20**2),
            wheel_speed=.35 * torch.exp(-(state[:, QD][:, bank.wheels] - ref[:, VELOCITIES][:, bank.wheels])
                                        .square().mean(-1) / 3.**2),
            wheel_center=cfg.wheel_position_weight * torch.exp(
                -(wheels - wheel_target).square().sum(-1) / cfg.wheel_position_sigma_m**2).mean(-1),
        )
        parts = {name: value * weight for name, value in tracking.items()}
        parts.update(
            slip=-cfg.wheel_lateral_slip_weight * (
                slip_contact * (lateral / cfg.wheel_lateral_slip_scale_m_s).square()).mean(-1),
            approach=.65 * torch.exp(-tcp_gap / .07**2) * (frame < marks[:, RELEASE])
            * ~(gate[:, PLACE].bool() | grasp),
            lift=2. * grip * (lifted / .10).clamp(0., 1.),
            grasp=4. * grasp, carry_hold=1.2 * (required & held), carry_progress=1.8 * progress,
            carry_missing=-.55 * (required & ~held), rim=8. * rim_event,
            settle=2. * settle, placement=15. * legal_placement, collision=-2. * collision,
            fall=-7. * fall, action=-regularize(action, last),
        )
        parts = {name: value.masked_fill(drop, 0.) for name, value in parts.items()}
        parts["drop"] = DROP_REWARD * drop
        keep = ~(switch | done)
        return sum(parts.values()), parts, cleared & keep, touched & keep
