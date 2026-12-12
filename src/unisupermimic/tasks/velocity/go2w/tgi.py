"""Terrain and reward configuration for the Go2W blind SuperMimic profile."""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import torch

from unisupermimic.rl.algos.supermimic.geometry import matvec

from .traversal import wheel_centers


@dataclass
class NoiseSchedule:
    enabled: bool = False
    initial_multiplier: float = 1.0
    final_multiplier: float = 0.5
    decay_iterations: int = 5000

    def multiplier(self, iteration):
        if not self.enabled:
            return 1.0
        phase = min(max(iteration, 0) / self.decay_iterations, 1.0)
        return self.initial_multiplier + phase * (self.final_multiplier - self.initial_multiplier)


@dataclass
class TerrainGroundingCfg:
    enabled: bool = False
    scan_resolution: tuple[int, int] = (21, 13)
    wheel_local_features: bool = True
    relief_mode: str = "raw"
    step_heights: tuple[float, ...] = (0.02, 0.04, 0.08, 0.12, 0.16, 0.20)
    tread: float = 0.30
    track_xy: float = 6.0
    sigma_xy: float = 0.25
    rolling_gate: bool = True
    posture_min: float = 0.002
    posture_max: float = 0.030
    posture_joints: tuple[float, float, float] = (1.0, 0.6, 0.5)
    leg_motion: float = 0.12
    wheel_lift: float = 0.20
    clearance_tolerance: float = 0.005
    clearance_scale: float = 0.05
    obstacle_progress: float = 0.50
    vertical_flat: float = 0.50
    vertical_rough: float = 0.08
    collision_cost: float = 0.20
    severe_collision_event_cost: float = 0.20
    collision_light_n: float = 10.0
    collision_severe_n: float = 60.0
    contact_n: float = 2.0
    force_scale_n: float = 100.0
    contact_loss: float = 0.10
    force_loss: float = 0.10
    collision_loss: float = 0.10
    exploration: str = "ou"
    rho: float = 0.95
    leg_noise: float = 0.15
    wheel_noise: float = 0.15
    hip_noise: float | None = None
    thigh_noise: float | None = None
    calf_noise: float | None = None
    noise_schedule: NoiseSchedule = field(default_factory=NoiseSchedule)
    severe_pos_weight: float = 1.0
    flat_seconds: float = 10.0
    terrain_seconds: float = 35.0

    @property
    def noise_by_joint(self):
        leg = tuple(
            self.leg_noise if value is None else value
            for value in (self.hip_noise, self.thigh_noise, self.calf_noise)
        )
        return leg * 4 + (self.wheel_noise,) * 4

    def validate(self):
        candidates = (
            self.track_xy,
            self.leg_motion,
            self.wheel_lift,
            self.obstacle_progress,
            self.vertical_flat,
            self.vertical_rough,
            self.collision_cost,
            self.severe_collision_event_cost,
            self.contact_loss,
            self.force_loss,
            self.collision_loss,
            *self.noise_by_joint,
            self.noise_schedule.initial_multiplier,
            self.noise_schedule.final_multiplier,
            self.clearance_tolerance,
            *self.posture_joints,
        )
        if any(not math.isfinite(x) or x < 0 for x in candidates):
            raise ValueError("V1 weight and exploration magnitudes must be finite and nonnegative")
        if self.noise_schedule.decay_iterations <= 0 or (
            self.noise_schedule.final_multiplier > self.noise_schedule.initial_multiplier
        ):
            raise ValueError("Exploration decay requires positive duration and nonincreasing scale")
        if not 1 <= self.severe_pos_weight <= 20:
            raise ValueError("Severe collision positive weight must be in [1, 20]")
        if tuple(self.scan_resolution) not in ((11, 7), (21, 13)):
            raise ValueError("Go2W TGI supports 77 or 273 scan points")
        if self.relief_mode not in ("raw", "plane_residual"):
            raise ValueError("Unknown terrain relief definition")
        if (
            len(self.step_heights) != 6
            or any(a >= b for a, b in zip(self.step_heights, self.step_heights[1:]))
            or not 0 < self.step_heights[0] <= self.step_heights[-1] <= 0.20
        ):
            raise ValueError("Expected six increasing positive step heights up to 20 cm")
        if not 0.25 <= self.tread <= 0.45:
            raise ValueError("Tread must fit the approach and landing geometry")
        if not 0 <= self.rho < 1 or self.exploration not in ("ou", "iid"):
            raise ValueError("Invalid time-correlated exploration settings")
        if not 0 < self.collision_light_n < self.collision_severe_n:
            raise ValueError("Invalid non-wheel contact thresholds")
        if min(self.force_scale_n, self.contact_n, self.sigma_xy, self.clearance_scale) <= 0:
            raise ValueError("Contact and reward scales must be positive")
        if not 0 <= self.posture_min <= self.posture_max or len(self.posture_joints) != 3:
            raise ValueError("Invalid adaptive posture weights")
        if not 0 < self.flat_seconds <= self.terrain_seconds:
            raise ValueError("Invalid Go2W episode lengths")

    @property
    def terrain_dim(self):
        return math.prod(self.scan_resolution) + 8 * self.wheel_local_features

    @property
    def auxiliary_dims(self):
        return {
            key: size
            for key, size, weight in (
                ("wheel_contact", 4, self.contact_loss),
                ("wheel_force", 12, self.force_loss),
                ("nonwheel_collision", 2, self.collision_loss),
            )
            if weight > 0
        }


@lru_cache(maxsize=16)
def scan_basis(nx, ny, device, dtype):
    x, y = torch.meshgrid(
        torch.linspace(-0.42, 0.78, nx, dtype=torch.float64),
        torch.linspace(-0.36, 0.36, ny, dtype=torch.float64),
        indexing="ij",
    )
    offsets = torch.stack((x.flatten(), y.flatten()), -1)
    design = torch.cat((offsets, torch.ones_like(offsets[:, :1])), -1)
    weights = torch.exp(-0.5 * ((offsets[:, 0] / 0.42).square() + (offsets[:, 1] / 0.28).square()))
    weighted = design.T * weights
    fit = torch.linalg.solve(weighted @ design, weighted)
    return tuple(t.to(device=device, dtype=dtype) for t in (offsets, design, fit))


def wheel_geometry(state, field):
    """Cylinder envelope for the asymmetric, 52 mm wide asset collision mesh."""
    centers = wheel_centers(state)
    hip = state[4][..., ::3]
    axis_local = torch.stack((torch.zeros_like(hip), hip.cos(), hip.sin()), -1)
    axis = matvec(state[1].unsqueeze(-3), axis_local)
    # Mesh source Y interval [-.07667, -.02486] is flipped by the left MJCF geoms.
    sign = centers.new_tensor([1, -1, 1, -1])
    centers = centers + 0.050764 * sign[..., None] * axis
    edges = (
        centers[..., None, :]
        + centers.new_tensor([-0.025908, 0, 0.025908])[:, None] * axis[..., None, :]
    )
    radial = (1 - axis[..., 2].square()).clamp_min(1e-8).sqrt()
    radial_z = 0.086 * radial
    radial_xy = 0.086 * (axis[..., 2] / radial)[..., None] * axis[..., :2]
    bottom_xy = edges[..., :2] + radial_xy[..., None, :]
    ground = field.ground_height(bottom_xy)
    valid = field.contains(bottom_xy).all(-1)
    distances = edges[..., 2] - radial_z[..., None] - ground
    # Use the nearest supporting slice across the tread width.
    clearance = distances.amin(-1)
    return clearance, ground.amax(-1) - ground.amin(-1), valid


def terrain_query(state, field, cfg, *, features_only=False):
    position, rotation = state[:2]
    nx, ny = cfg.scan_resolution
    offsets, design, fit = scan_basis(nx, ny, position.device, position.dtype)
    yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    c, s = yaw.cos()[..., None], yaw.sin()[..., None]
    x, y = offsets.unbind(-1)
    points = position[..., None, :2] + torch.stack((c * x - s * y, s * x + c * y), -1)
    height = field.ground_height(points)
    scan = position[..., 2, None] - height
    clearance = wheel_relief = valid_wheels = None
    if cfg.wheel_local_features or not features_only:
        clearance, wheel_relief, valid_wheels = wheel_geometry(state, field)
    features = scan
    if cfg.wheel_local_features:
        features = torch.cat((scan, clearance, wheel_relief), -1)
    if features_only:
        return features
    centered = height - height.mean(-1, keepdim=True)
    plane = centered @ fit.T
    residual = centered - plane @ design.T
    # Exact steps and rough surfaces use world-up. Smooth slopes retain the fitted normal.
    discontinuity = residual.amax(-1) - residual.amin(-1)
    slope = plane[..., :2]
    cap = math.tan(math.radians(25))
    slope = slope * (cap / slope.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
    planar = (1 - (discontinuity - 0.009) / 0.020).clamp(0, 1)
    valid = field.contains(points).all(-1)
    sx, sy = (slope * (planar * valid)[..., None]).unbind(-1)
    c, s = c.squeeze(-1), s.squeeze(-1)
    normal = torch.stack((-c * sx + s * sy, -s * sx - c * sy, torch.ones_like(sx)), -1)
    normal = torch.nn.functional.normalize(normal, dim=-1)
    local = (offsets[:, 0].abs() <= 0.42) & (offsets[:, 1].abs() <= 0.30)
    surface = residual if cfg.relief_mode == "plane_residual" else centered
    high = surface.masked_fill(~local, -torch.inf).amax(-1)
    low = surface.masked_fill(~local, torch.inf).amin(-1)
    return normal, high - low, valid, clearance, valid_wheels


def adaptive_reward(state, command, default, geometry, collision, cfg, sigma_yaw, yaw_weight):
    _, rotation, velocity, angular, q, qd = state
    _, relief, valid, clearance, valid_wheels = geometry
    body_v = matvec(rotation.transpose(-1, -2), velocity)
    yaw = matvec(rotation.transpose(-1, -2), angular)[..., 2]
    error = body_v[..., :2] - command[..., :2]
    terrain_gate = ((0.06 - relief) / 0.04).clamp(0, 1) * valid
    command_gate = torch.exp(-(command[..., 1] / 0.25).square() - command[..., 2].square())
    rolling = terrain_gate * command_gate if cfg.rolling_gate else torch.ones_like(terrain_gate)
    posture = cfg.posture_min + (cfg.posture_max - cfg.posture_min) * rolling
    vertical = cfg.vertical_rough + (cfg.vertical_flat - cfg.vertical_rough) * terrain_gate
    speed = command[..., :2].norm(dim=-1)
    along = (body_v[..., :2] * command[..., :2]).sum(-1) / speed.clamp_min(0.1)
    progress = (along / speed.clamp_min(0.2)).clamp(-1, 1)
    obstacle = ((relief - 0.02) / 0.08).clamp(0, 1) * valid * (speed > 0.1)
    joint_error = (q - default).reshape(*q.shape[:-1], 4, 3).square()
    raw = {
        "track_xy": torch.exp(-error.square().sum(-1) / cfg.sigma_xy**2),
        "track_yaw": torch.exp(-((yaw - command[..., 2]) / sigma_yaw).square()),
        "leg_joint_deviation": (joint_error * q.new_tensor(cfg.posture_joints)).sum((-1, -2)),
        "rolling_leg_motion": qd[..., :12].square().mean(-1),
        "unnecessary_wheel_lift": (
            (torch.relu(clearance - cfg.clearance_tolerance) / cfg.clearance_scale).square()
            * valid_wheels
        ).sum(-1),
        "obstacle_progress": progress,
        "nonwheel_collision": collision,
        "base_lin_vel_z": velocity[..., 2].square(),
    }
    weights = {
        "track_xy": cfg.track_xy,
        "track_yaw": yaw_weight,
        "leg_joint_deviation": -posture,
        "rolling_leg_motion": -cfg.leg_motion * rolling,
        "unnecessary_wheel_lift": -cfg.wheel_lift * rolling,
        "obstacle_progress": cfg.obstacle_progress * obstacle,
        "nonwheel_collision": -cfg.collision_cost,
        "base_lin_vel_z": -vertical,
    }
    return {key: value * weights[key] for key, value in raw.items()}, raw, rolling


def ou_noise(state, innovation, rho):
    return rho * state + math.sqrt(1 - rho**2) * innovation
