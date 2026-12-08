"""World-frame geometry shared by the scene, solver and learning interface."""

from dataclasses import dataclass, field

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class SurfaceGeometry:
    slope_angle: float
    friction: float
    valid_support_region: tuple[tuple[float, float], tuple[float, float]]
    origin_world: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        if not 0 <= self.slope_angle <= 90 or self.friction <= 0:
            raise ValueError("Expected slope in [0, 90] degrees and positive friction")

    @property
    def tangent_up_world(self):
        angle = np.deg2rad(self.slope_angle)
        return np.array([np.cos(angle), 0.0, np.sin(angle)])

    @property
    def tangent_lateral_world(self):
        return np.array([0.0, 1.0, 0.0])

    @property
    def normal_world(self):
        return np.cross(self.tangent_up_world, self.tangent_lateral_world)

    @property
    def frame(self):
        return np.column_stack(
            (self.tangent_up_world, self.tangent_lateral_world, self.normal_world)
        )

    def surface_to_world(self, u, v, offset=0.0):
        return (
            np.stack(np.broadcast_arrays(u, v, offset), axis=-1) @ self.frame.T + self.origin_world
        )

    def world_to_surface(self, position):
        return (np.asarray(position) - self.origin_world) @ self.frame

    def signed_distance(self, position):
        return self.world_to_surface(position)[..., 2]

    def project_to_surface(self, position):
        return np.asarray(position) - self.signed_distance(position)[..., None] * self.normal_world

    def at_height(self, height, lateral, offset=0.0):
        up_z = self.tangent_up_world[2]
        if up_z == 0:
            raise ValueError("A horizontal plane does not define a unique point at a world height")
        u = (height - self.origin_world[2] - offset * self.normal_world[2]) / up_z
        return self.surface_to_world(u, lateral, offset)

    def contains(self, u, v, clearance=0.0):
        (ulo, uhi), (vlo, vhi) = self.valid_support_region
        return (
            (ulo + clearance <= u)
            & (u <= uhi - clearance)
            & (vlo + clearance <= v)
            & (v <= vhi - clearance)
        )


@dataclass(frozen=True)
class ButtonGeometry:
    diameter: float
    protrusion: float
    spacing: float
    travel: float
    trigger: float
    spring: float
    damping: float
    friction: float
    adjacent: bool

    @property
    def radius(self):
        return self.diameter / 2.0
