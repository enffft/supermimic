"""Differentiable full-return Actor learning with the physical tracking reward."""

from typing import NamedTuple

import torch

from supermimic.sugarv2.command_latent import physical_observation, reference_conditions
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_ppo_reward import RewardContext
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, TASK, soft_fall
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_world_model import BASKET_SUPPORT, COLLISION, STATE_DIM
from supermimic.world_model.dynamics import MLP

CRITIC_INPUT = STATE_DIM + 23 + 4 + 6 + 56 + 1


class ImaginationState(NamedTuple):
    state: torch.Tensor
    previous: torch.Tensor
    contacts: torch.Tensor
    history: torch.Tensor
    gate: torch.Tensor
    frame: torch.Tensor
    cleared: torch.Tensor
    touched: torch.Tensor


def execute_teacher(actor, bank, raw, clip, frame, gate):
    motion = actor.decoder.motion(raw)
    if bank.reference_gripper:
        motion = reference_gripper_motion(motion, bank, clip, frame, gate)
    # Let nonfinite imaginations reach the learner's checked gradient norm.
    # A CUDA device assertion would invalidate the context before diagnostics.
    return motion_to_motor23(motion, bank.execution_spec, validate=False)


def mask_rows(mask, live, dead):
    return torch.where(mask.reshape(mask.shape + (1,) * (live.ndim - 1)), live, dead)


def lambda_returns(rewards, continuation, next_values, gamma=0.99, lam=0.95):
    carry = next_values[-1]
    result = []
    for index in reversed(range(len(rewards))):
        value = torch.where(
            continuation[index] != 0, (1 - lam) * next_values[index] + lam * carry, 0.0
        )
        carry = rewards[index] + gamma * continuation[index] * value
        result.append(carry)
    return torch.stack(result[::-1])


class TrackingImagination:
    def __init__(self, bank, actor, model, reward):
        self.bank, self.actor, self.model = bank, actor, model
        self.reward = reward
        self.spec = bank.execution_spec
        self.step_fn = self.step
        self.return_fn = lambda_returns

    @staticmethod
    def critic(device):
        return MLP(CRITIC_INPUT, (256, 128, 64), 1).to(device)

    def condition(self, current, clip):
        return reference_conditions(self.bank, current.state, clip, current.frame, current.gate)

    def critic_features(self, current, task, command, reference):
        reference = self.actor.normalize_reference(reference)[:, :56]
        normalized = self.model.state_norm(self.model.local_state(current.state, current.contacts))
        connected = current.gate[:, ASSIST_ACTIVE : ASSIST_ACTIVE + 1].to(normalized.dtype)
        # Previous action is useful for value fitting. Its explicit attachment
        # is detached for the Actor bootstrap, preserving only the state path.
        return torch.cat(
            (
                normalized,
                current.previous.detach(),
                task / self.actor.decoder.task_scale,
                command / self.actor.decoder.command_scale,
                reference,
                connected,
            ),
            -1,
        )

    def step(self, current, clip, active=None, initial=None, *, details=None):
        bank = self.bank
        state, last, contacts, history, gate, frame, cleared, touched = current
        task, command, future = self.condition(current, clip)
        raw = self.actor(history, task, command, future)
        motor = execute_teacher(self.actor, bank, raw, clip, frame, gate)
        controlled, assist_drop, _ = bank.assist_control(state.detach(), motor.detach(), gate)
        connected = controlled[:, ASSIST_ACTIVE].bool()
        prediction = self.model(state, motor, last, contacts, connected)
        following = prediction.state
        reward_frame, new_gate, done, switch, events = bank.interaction(
            following.detach(),
            motor.detach(),
            clip,
            frame,
            controlled,
            prediction.contacts[:, BASKET_SUPPORT].detach() > 0.5,
            assist_drop=assist_drop,
        )
        following_gate = torch.where(switch[:, None], 0, new_gate)
        following_gate[:, TASK] = new_gate[:, TASK] + switch.long()
        stationary = bank.stationary(clip, reward_frame, new_gate)
        stationary = (reward_frame <= frame) | (False if stationary is None else stationary)
        context = RewardContext(
            following_gate,
            connected,
            assist_drop,
            prediction.contacts[:, COLLISION].detach() > 0.5,
            cleared,
            touched,
        )
        value, terms, cleared, touched = self.reward.evaluate(
            following,
            clip,
            reward_frame,
            gate,
            motor,
            last,
            events,
            done,
            switch,
            context,
            stationary=stationary,
        )
        boundary = done | switch
        continuation = torch.where(boundary, 0.0, 1 - soft_fall(following, bank.signature[1], 0.015, 0.025))
        observation = physical_observation(following, motor, bank.signature[1])
        history = torch.cat((history[:, 1:], observation[:, None]), 1)
        next_state = ImaginationState(
            following, motor, prediction.contacts, history, new_gate, reward_frame, cleared, touched
        )
        with torch.no_grad():
            features = self.critic_features(current, task, command, future)
        if details is not None:
            details.append({
                "raw": raw, "motor": motor, "state": following, "contacts": prediction.contacts,
                "logits": prediction.logits, "continuation": continuation, "frame": reward_frame,
                "gate": new_gate, "connected": connected, "events": events, "switch": switch,
                "done": done, "terms": terms,
            })
        if active is None:
            return next_state, value, continuation, features, motor
        # A hard boundary ends this sequence. Later fixed-shape calls use its
        # finite, detached real seed. Soft fall survival remains differentiable.
        following_active = active & ~boundary
        next_state = ImaginationState(*(
            mask_rows(following_active, value, seed.detach())
            for value, seed in zip(next_state, initial, strict=True)
        ))
        return (next_state, torch.where(active, value, 0.0),
                torch.where(active, continuation, 0.0), mask_rows(active, features, 0.0),
                motor, following_active)

    def rollout(self, seed, target, horizon, gamma, lam, *, trace=None, details=None):
        clip = seed["clip"]
        current = ImaginationState(*(seed[name] for name in ImaginationState._fields))
        initial = current
        active = torch.ones_like(clip, dtype=torch.bool)
        rewards, continuations, features = [], [], []
        alive = torch.ones_like(clip, dtype=current.state.dtype)
        process = torch.zeros_like(alive)
        survival = []
        for t in range(horizon):
            if details is None:
                result = self.step_fn(current, clip, active, initial)
            else:
                result = self.step(current, clip, active, initial, details=details)
                details[-1]["survival"] = alive
                details[-1]["hard_active"] = active
                details[-1]["value"] = target(result[3]).squeeze(-1)
            current, reward, cont, x, motor, active = result
            survival.append(alive.detach())
            process = process + gamma**t * alive * reward
            alive = alive * cont
            rewards.append(reward.detach())
            continuations.append(cont.detach())
            features.append(x)
            if trace is not None:
                trace.append((motor, reward, current.state))
        task, command, future = self.condition(current, clip)
        terminal_features = self.critic_features(current, task, command, future)
        terminal_value = torch.where(active, target(terminal_features).squeeze(-1), 0.0)
        terminal = gamma**horizon * alive * terminal_value
        with torch.no_grad():
            # All TD targets are evaluated once against the same target weights.
            x = torch.stack(features)
            successors = torch.cat((x[1:], terminal_features.detach()[None]), dim=0)
            cont = torch.stack(continuations)
            values = torch.where(cont != 0, target(successors).squeeze(-1), 0.0)
            targets = self.return_fn(
                torch.stack(rewards), cont, values, gamma, lam
            )
        if details is not None:
            details[-1]["terminal_value"] = terminal_value
            details[-1]["targets"] = targets
        return process.mean(), terminal.mean(), x, targets, torch.stack(survival)
