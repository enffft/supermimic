"""Reproducible command schedules and evaluation-only Go2W conditions."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

AXES = ("vx", "vy", "wz")
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    kind: str = "flat"
    level: int = 0
    command: tuple = ZERO
    seconds: float = 10.0
    profile: str = "static"
    phases: tuple = ()
    sine_hz: float = 0.
    tread: float = .30
    yaw_deg: float | None = None
    wheel_friction: float = .8
    spawn_x: float = 0.
    pitch_deg: float = 0.
    joint_randomization: bool = False

    def schedule(self, time):
        if self.profile == "static":
            return np.broadcast_to(self.command, (len(time), 3))
        if self.profile == "steps":
            index = np.minimum((time * len(self.phases) / self.seconds + 1.e-8).astype(int), len(self.phases) - 1)
            return np.asarray(self.phases)[index]
        if self.profile == "ramp":
            envelope = 1.0 - abs(2.0 * time / self.seconds - 1.0)
        elif self.profile == "sine":
            envelope = np.sin(2.0 * np.pi * self.sine_hz * time)
        else:
            raise ValueError(self.profile)
        return envelope[:, None] * np.asarray(self.command)


def axis_command(axis, value):
    return tuple(value if i == axis else 0.0 for i in range(3))


def formatted(values):
    return "_".join(f"{v:+.3f}" for v in values)


def sweep(lo, hi, step):
    return [round(lo + step * i, 8) for i in range(round((hi - lo) / step) + 1)]


def flat_cases(config):
    f = config["flat"]
    T = f["static_seconds"]
    yield Condition("stop", "single", seconds=T)
    yield Condition("stop_long", "stop_long", seconds=f["stop_long_seconds"])
    for a, bounds in enumerate(f["sweep"]):
        for value in sweep(*bounds):
            if value:
                yield Condition(f"{AXES[a]}_{value:+.3f}", "single", command=axis_command(a, value), seconds=T)
    for a, b in combinations(range(3), 2):
        for va, vb in product(f["coupled"][a], f["coupled"][b]):
            if va and vb:
                command = tuple(va if i == a else vb if i == b else 0.0 for i in range(3))
                yield Condition(f"{AXES[a]}_{AXES[b]}_{formatted((va, vb))}", "coupled", command=command, seconds=T)

    def steps(name, *phases):
        return Condition(name, "dynamic", command=phases[-1], seconds=f["step_seconds"] * len(phases),
                         profile="steps", phases=phases)

    for a, amplitudes in enumerate(f["low_starts"]):
        for v in amplitudes + (f["mid_starts_vx"] if a == 0 else []):
            for sign in (-1, 1):
                yield steps(f"start_{AXES[a]}_{sign*v:+.3f}", ZERO, axis_command(a, sign * v))
    for a, v in enumerate((.3, .2, .4)):
        yield steps(f"brake_{AXES[a]}", axis_command(a, v), ZERO)
        for sign in (-1, 1):
            yield steps(f"reverse_{AXES[a]}_{sign:+d}", axis_command(a, sign*v), axis_command(a, -sign*v))
        yield Condition(f"ramp_{AXES[a]}", "dynamic", command=axis_command(a, v), seconds=20., profile="ramp")
        for hz in f["sine_hz"]:
            yield Condition(f"sine_{AXES[a]}_{hz:g}hz", "dynamic", command=axis_command(a, f["sine_amplitudes"][a]),
                            seconds=f["sine_seconds"], profile="sine", sine_hz=hz)
    yield steps("switch_modes", (.3, 0., 0.), (0., .2, 0.), (0., 0., .4), ZERO)


def terrain_cases(config, suite):
    t = config["terrain"]
    if suite == "stairs":
        for kind, level, v in product(("up", "down"), range(len(t["stair_heights_m"])), t["stair_vx"]):
            yield Condition(f"{kind}_{level}_{v:g}", "stairs", kind=kind, level=level, command=(v, 0., 0.))
    elif suite == "aux":
        for kind in ("rubble", "slope", "slope_down", "single_up", "single_down"):
            levels = t["single_step_levels"] if kind.startswith("single") else t["rough_slope_levels"]
            for level in levels:
                for v in t["aux_vx"]:
                    yield Condition(f"{kind}_{level}_{v:g}", "aux", kind, level, (v, 0., 0.))
                if not kind.startswith("single"):
                    for cmd in t["aux_coupled_commands"]:
                        yield Condition(f"{kind}_{level}_{formatted(cmd)}", "aux_coupled", kind, level,
                                        tuple(cmd), seconds=15.)
    elif suite == "robust":
        for kind, level, v, yaw in product(("up", "down"), t["robust_levels"], t["robust_vx"], t["yaw_deg"]):
            yield Condition(f"{kind}_{level}_{v:g}_yaw_{yaw:g}", "yaw", kind, level, (v, 0., 0.), yaw_deg=yaw)
        for kind, level, v in product(("up", "down"), (3, 5), t["robust_secondary_vx"]):
            for field, family, values in (
                ("wheel_friction", "friction", t["wheel_friction"]),
                ("spawn_x", "spawn", t["spawn_x_offset_m"]),
                ("tread", "tread", t["tread_m"]),
                ("pitch_deg", "pitch", t["pitch_deg"]),
            ):
                for value in values:
                    yield Condition(f"{kind}_{level}_{v:g}_{family}_{value:g}", family, kind, level, (v, 0., 0.),
                                    **{field: value})
            yield Condition(f"{kind}_{level}_{v:g}_joint", "joint", kind, level, (v, 0., 0.),
                            joint_randomization=True)


def finish_x(condition):
    if condition.kind in ("up", "down"):
        return 2.8 + 4. * (condition.tread - .30)
    if condition.kind in ("single_up", "single_down"):
        return 1.6
    return .9 if condition.kind == "slope_down" else 5.4


def direction(condition):
    return -1. if condition.kind == "slope_down" else 1.


def time_budget(condition, spawn_x, config):
    if condition.kind == "flat" or condition.family == "aux_coupled":
        return np.full_like(spawn_x, condition.seconds, dtype=float)
    t = config["terrain"]
    distance = np.maximum(0., direction(condition) * (finish_x(condition) - spawn_x))
    return np.maximum(t["min_timeout_s"], t["time_budget_distance_multiplier"] * distance / condition.command[0]
                      + t["time_budget_slack_s"])


def group_key(case):
    # Separate the very slow trials so their horizons do not pad faster trials.
    v = case.command[0]
    bucket = (0 if v <= .05 else 1 if v <= .10 else 2 if v <= .20 else 3)
    if case.kind == "flat" or case.family == "aux_coupled":
        bucket = case.seconds
    return (case.family == "joint", case.kind, case.level, case.tread, bucket)
