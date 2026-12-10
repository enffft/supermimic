"""World model, goal-conditioned policy, and critic for SuperMimic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from unisupermimic.rl.contracts.layout import DirectPolicySpec, StateLayout
from unisupermimic.rl.contracts.supermimic import State

from .geometry import invariant_features, matmul, matvec, so3_exp, so3_log, yaw_mat

if TYPE_CHECKING:
    from torch.nn.modules.module import _IncompatibleKeys


def mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    act: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for hidden_dim in hidden:
        layers.append(nn.Linear(dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(act())
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean and variance, frozen once ``max_count`` is reached."""

    # When True, the freeze test and the buffer update run on-device (``torch.where``)
    # instead of a host-side ``if``, avoiding a CPU<->GPU sync in the training loop.
    no_sync: bool = False

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.mean: torch.Tensor
        self.var: torch.Tensor
        self.count: torch.Tensor
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if not self.no_sync and self.count >= self.max_count:
            return
        batch_count = x.shape[0]
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        mean = self.mean + delta * batch_count / total
        var = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        ) / total
        if self.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, total, self.count))
        else:
            self.mean.copy_(mean)
            self.var.copy_(var)
            self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run an MLP under optional autocast, returning fp32 for state arithmetic."""
    if AMP_DTYPE is None:
        return net(x)
    device_type = x.device.type
    if device_type not in ("cuda", "mps"):
        return net(x)
    with torch.autocast(device_type, dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Predict frame-local state increments and integrate them in fp32.

    ``structured`` switches the model from direct increments to semi-implicit
    integration: velocities are predicted as increments, while positions are
    integrated from a trapezoidal velocity drift and a learned residual correction.
    """

    # Four semi-implicit substeps with a linearly changing velocity imply that the
    # new velocity contributes (n + 1) / (2n) = 0.625 of the position drift.
    DRIFT_NEW_VELOCITY_WEIGHT = 0.625

    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        num_joints: int = 29,
        context_dim: int = 33,
        structured: bool = False,
        dt: float = 0.02,
        terrain_dim: int = 0,
        state_layout: StateLayout | None = None,
        auxiliary_dims: dict[str, int] | None = None,
    ):
        super().__init__()
        if dt <= 0:
            raise ValueError(f"WorldModel dt must be positive, got {dt}")
        self.state_layout = state_layout or StateLayout.legacy(num_joints)
        self.num_joints = self.state_layout.action_dim
        self.context_dim = context_dim
        self.structured = structured
        self.dt = dt
        if terrain_dim < 0:
            raise ValueError("World Model terrain dimension must be nonnegative")
        self.terrain_dim = terrain_dim
        self.in_dim = self.state_layout.invariant_dim + self.state_layout.action_dim + context_dim + terrain_dim
        self.out_dim = self.state_layout.increment_dim
        self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
        output = self.net[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        if auxiliary_dims:
            self.auxiliary_heads = nn.ModuleDict({
                key: nn.Linear(output.in_features, width) for key, width in auxiliary_dims.items()
            })
            if "nonwheel_collision" in self.auxiliary_heads:
                with torch.no_grad():
                    bias = self.auxiliary_heads["nonwheel_collision"].bias
                    bias.copy_(bias.new_tensor([-3.0, -4.0]))
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        # Plain state-increment statistics remain the error scale even when the
        # network output changes to velocity increments plus position residuals.
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(
        self,
        state: State,
        action: torch.Tensor,
        normalized_context: torch.Tensor,
        terrain_scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = (invariant_features(state), action, normalized_context)
        if self.terrain_dim:
            if terrain_scan is None or terrain_scan.shape != (*action.shape[:-1], self.terrain_dim):
                raise ValueError("terrain-conditioned WM requires aligned terrain features")
            parts += (terrain_scan,)
        elif terrain_scan is not None:
            raise ValueError("flat WM does not accept terrain features")
        return torch.cat(parts, -1)

    def _drift(
        self,
        state: State,
        next_lin_vel: torch.Tensor,
        next_ang_vel: torch.Tensor,
        next_joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the semi-implicit position drift in each increment's local frame."""
        _, rotation, lin_vel, ang_vel, _, joint_vel = state
        heading = yaw_mat(rotation)
        old_weight = self.dt * (1 - self.DRIFT_NEW_VELOCITY_WEIGHT)
        new_weight = self.dt * self.DRIFT_NEW_VELOCITY_WEIGHT
        return (
            matvec(
                heading.transpose(-1, -2),
                old_weight * lin_vel + new_weight * next_lin_vel,
            ),
            matvec(
                rotation.transpose(-1, -2),
                old_weight * ang_vel + new_weight * next_ang_vel,
            ),
            (old_weight * joint_vel + new_weight * next_joint_vel)[
                ..., self.state_layout.position_velocity_indices
            ],
        )

    @staticmethod
    def increments(state: State, next_state: State) -> torch.Tensor:
        """Return frame-local increments from ``state`` to ``next_state``."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        next_position, next_rotation, next_lin_vel, next_ang_vel, next_joint_pos, next_joint_vel = (
            next_state
        )
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                matvec(heading.transpose(-1, -2), next_position - position),
                so3_log(matmul(rotation_t, next_rotation)),
                matvec(rotation_t, next_lin_vel - lin_vel),
                matvec(rotation_t, next_ang_vel - ang_vel),
                next_joint_pos - joint_pos,
                next_joint_vel - joint_vel,
            ),
            -1,
        )

    def targets(self, state: State, next_state: State) -> torch.Tensor:
        """Return the regression layout used by the final network layer."""
        increment = self.increments(state, next_state)
        if not self.structured:
            return increment

        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel = increment.split(
            self.state_layout.increment_sizes, -1
        )
        position_drift, rotation_drift, joint_pos_drift = self._drift(
            state,
            next_state[2],
            next_state[3],
            next_state[5],
        )
        return torch.cat(
            (
                d_position - position_drift,
                d_rotation - rotation_drift,
                d_lin_vel,
                d_ang_vel,
                d_joint_pos - joint_pos_drift,
                d_joint_vel,
            ),
            -1,
        )

    def step(
        self,
        state: State,
        action: torch.Tensor,
        normalized_context: torch.Tensor,
        terrain_scan: torch.Tensor | None = None,
    ) -> State:
        next_state, _ = self.step_with_auxiliary(state, action, normalized_context, terrain_scan)
        return next_state

    def step_with_auxiliary(self, state, action, normalized_context, terrain_scan=None):
        inputs = self.in_norm(self.inputs(state, action, normalized_context, terrain_scan))
        heads = getattr(self, "auxiliary_heads", None)
        if heads is None:
            prediction = run_mlp(self.net, inputs)
            aux = {}
        else:
            with torch.autocast(device_type=inputs.device.type, dtype=AMP_DTYPE,
                                enabled=AMP_DTYPE is not None):
                latent = inputs
                for layer in list(self.net)[:-1]:
                    latent = layer(latent)
                prediction = self.net[-1](latent).float()
                aux = {key: head(latent).float() for key, head in heads.items()}
        increment = prediction * self.out_norm.std() + self.out_norm.mean
        return self.integrate(state, increment), aux

    def integrate(self, state: State, increment: torch.Tensor) -> State:
        """Integrate a denormalized output in the layout of :meth:`targets`."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        heading = yaw_mat(rotation)
        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel = increment.split(
            self.state_layout.increment_sizes, -1
        )
        next_lin_vel = lin_vel + matvec(rotation, d_lin_vel)
        next_ang_vel = ang_vel + matvec(rotation, d_ang_vel)
        next_joint_vel = joint_vel + d_joint_vel
        if self.structured:
            position_drift, rotation_drift, joint_pos_drift = self._drift(
                state, next_lin_vel, next_ang_vel, next_joint_vel
            )
            d_position = d_position + position_drift
            d_rotation = d_rotation + rotation_drift
            d_joint_pos = d_joint_pos + joint_pos_drift

        next_position = position + matvec(heading, d_position)
        next_rotation = matmul(rotation, so3_exp(d_rotation))
        return (
            next_position,
            next_rotation,
            next_lin_vel,
            next_ang_vel,
            joint_pos + d_joint_pos,
            next_joint_vel,
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> "_IncompatibleKeys":
        """Load checkpoints from before the separate increment normalizer.

        For an unstructured model, ``out_norm`` and ``inc_norm`` describe the
        identical targets, so old checkpoints can safely copy the former. A
        structured checkpoint must already contain the new normalizer.
        """
        values = dict(state_dict)
        missing_increment_norm = not any(key.startswith("inc_norm.") for key in values)
        if missing_increment_norm and not self.structured:
            for suffix in ("mean", "var", "count"):
                values[f"inc_norm.{suffix}"] = values[f"out_norm.{suffix}"]
        return super().load_state_dict(values, strict=strict, assign=assign)

    def initialize_from_flat(self, source: "WorldModel") -> None:
        """Exact same-UniLab protocol expansion; optimizer state is deliberately fresh."""
        if (
            self.state_layout != source.state_layout
            or source.terrain_dim != 0
            or self.terrain_dim != 77
            or (self.num_joints, self.context_dim, self.structured, self.dt)
            != (source.num_joints, source.context_dim, source.structured, source.dt)
        ):
            raise ValueError("Incompatible WM protocol; cannot expand")
        values = {k: v.clone() for k, v in source.state_dict().items()}
        weight = torch.zeros_like(self.net[0].weight)
        weight[:, : source.in_dim] = values["net.0.weight"]
        values["net.0.weight"] = weight
        for name, fill in (("mean", 0.0), ("var", 1.0)):
            old = values[f"in_norm.{name}"]
            values[f"in_norm.{name}"] = torch.cat((old, old.new_full((77,), fill)))
        self.load_state_dict(values, strict=True)

    @staticmethod
    def state_error(predicted_state: State, state: State) -> torch.Tensor:
        """Return frame-local errors in the same layout as ``targets``."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        (
            predicted_position,
            predicted_rotation,
            predicted_lin_vel,
            predicted_ang_vel,
            predicted_joint_pos,
            predicted_joint_vel,
        ) = predicted_state
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                matvec(heading.transpose(-1, -2), predicted_position - position),
                so3_log(matmul(rotation_t, predicted_rotation)),
                matvec(rotation_t, predicted_lin_vel - lin_vel),
                matvec(rotation_t, predicted_ang_vel - ang_vel),
                predicted_joint_pos - joint_pos,
                predicted_joint_vel - joint_vel,
            ),
            -1,
        )


class Policy(nn.Module):
    """Encode a goal and decode it together with an observation history."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        num_joints: int = 29,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        goal_mode: str = "encoded",
        direct_spec: DirectPolicySpec | None = None,
    ):
        super().__init__()
        self.hist = hist
        self.goal_mode = goal_mode
        if goal_mode == "direct":
            spec = direct_spec or DirectPolicySpec()
            if (obs_dim, goal_dim, num_joints, hist) != (
                sum(spec.widths), spec.goal_dim, spec.action_dim, spec.history
            ):
                raise ValueError("Direct policy dimensions disagree with task observation schema")
            self.direct_spec = spec
            # Original actor: term-major history, fixed scales, SiLU, tanh.
            # No encoder, adaptive normalization, context, or reference input.
            self.dec = mlp(obs_dim * hist + goal_dim, hidden, num_joints, act=nn.SiLU)
            self.obs_norm = FixedNorm(obs_dim)
            self.goal_norm = FixedNorm(goal_dim)
            self.register_buffer(
                "obs_scale",
                torch.cat(
                    [
                        torch.full((hist * width,), scale)
                        for width, scale in zip(spec.widths, spec.scales)
                    ]
                ),
            )
            output = self.dec[-1]
            nn.init.orthogonal_(output.weight, gain=0.01)
            nn.init.zeros_(output.bias)
            return
        if goal_mode != "encoded":
            raise ValueError(f"unsupported goal_mode={goal_mode!r}")
        self.enc = mlp(goal_dim, hidden, z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, hidden, num_joints)
        output = self.dec[-1]
        assert isinstance(output, nn.Linear)
        with torch.no_grad():
            output.weight.mul_(0.01)
            output.bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Consume ``(batch, hist, obs_dim)`` observations, newest last."""
        if self.goal_mode == "direct":
            parts = obs_hist.split(self.direct_spec.widths, -1)
            history = torch.cat([part.flatten(-2) for part in parts], -1)
            return torch.tanh(run_mlp(self.dec, torch.cat((history * self.obs_scale, goal), -1)))
        latent = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        obs = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((latent, obs), -1))


class FixedNorm(nn.Module):
    """Identity interface for task-owned fixed input scales."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))

    def update(self, x: torch.Tensor) -> None:
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int] = (256, 128)):
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


__all__ = ["AMP_DTYPE", "Critic", "Policy", "RunningNorm", "WorldModel", "run_mlp"]
