"""Differentiable full-return Actor learning with the physical tracking reward."""

from typing import NamedTuple

import torch

from supermimic.sugarv2.command_latent import physical_observation, reference_conditions
from supermimic.sugarv2.dynamic_execution import compose_motion
from supermimic.sugarv2.dynamic_ppo_reward import RewardContext
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, TASK, soft_fall
from supermimic.sugarv2.learned_dynamics import physical_proprioception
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


def execute_teacher(actor, dynamics, spec, state, raw):
    torque, _ = dynamics.limited(physical_proprioception(state)[:, None])
    return compose_motion(actor.decoder.motion(raw), torque, spec)[0]


def lambda_returns(rewards, continuation, next_values, gamma=0.99, lam=0.95):
    carry = next_values[-1]
    result = []
    for index in reversed(range(len(rewards))):
        carry = rewards[index] + gamma * continuation[index] * (
            (1 - lam) * next_values[index] + lam * carry
        )
        result.append(carry)
    return torch.stack(result[::-1])


class TrackingImagination:
    def __init__(self, bank, actor, dynamics, model, reward):
        self.bank, self.actor, self.dynamics, self.model = bank, actor, dynamics, model
        self.reward = reward
        self.spec = bank.execution_spec
        self.step_fn = self.step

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

    def step(self, current, clip):
        bank = self.bank
        state, last, contacts, history, gate, frame, cleared, touched = current
        task, command, future = self.condition(current, clip)
        raw = self.actor(history, task, command, future)
        motor = execute_teacher(self.actor, self.dynamics, self.spec, state, raw)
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
        value, _, cleared, touched = self.reward.evaluate(
            state,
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
        continuation = (1 - soft_fall(following, bank.signature[1], 0.015, 0.025)) * ~(
            done | switch
        )
        observation = physical_observation(following, motor, bank.signature[1])
        history = torch.cat((history[:, 1:], observation[:, None]), 1)
        # There is no next-ball model. Keep the outgoing target index after the
        # boundary for finite tensor shapes, with zero contribution thereafter.
        next_state = ImaginationState(
            following, motor, prediction.contacts, history, new_gate, reward_frame, cleared, touched
        )
        with torch.no_grad():
            features = self.critic_features(current, task, command, future)
        return next_state, value, continuation, features, motor

    def rollout(self, seed, target, horizon, gamma, lam, *, trace=None):
        clip = seed["clip"]
        current = ImaginationState(*(seed[name] for name in ImaginationState._fields))
        rewards, continuations, features = [], [], []
        alive = torch.ones_like(clip, dtype=current.state.dtype)
        process = torch.zeros_like(alive)
        survival = []
        for t in range(horizon):
            current, reward, cont, x, motor = self.step_fn(current, clip)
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
        terminal = gamma**horizon * alive * target(terminal_features).squeeze(-1)
        with torch.no_grad():
            # All TD targets are evaluated once against the same target weights.
            x = torch.stack(features)
            successors = torch.cat((x[1:], terminal_features.detach()[None]), dim=0)
            values = target(successors).squeeze(-1)
            targets = lambda_returns(
                torch.stack(rewards), torch.stack(continuations), values, gamma, lam
            )
        return process.mean(), terminal.mean(), x, targets, torch.stack(survival)
