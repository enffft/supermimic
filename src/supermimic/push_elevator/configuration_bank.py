"""Offline support configuration bank with exact task lookup and failure records."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .scene import Scene
from .workspace import SolveResult, SupportConfiguration, solve


@dataclass(frozen=True, order=True)
class TaskKey:
    slope: int
    distance: float
    lateral: float
    leg: str
    auxiliary: bool = False


def scene_for(config, source, key, *, visual=False, overrides=None):
    config = deepcopy(config)
    config["scene"].update(
        slope=key.slope, button_surface_distance=key.distance, button_lateral=key.lateral
    )
    if overrides:
        config["scene"].update(overrides)
    return Scene(config, source, visual=visual)


def scenes_match(scene, reference):
    """Only matching contact geometry and loads may reuse certified reset states."""
    names = (
        "slope",
        "button_surface_distance",
        "button_lateral",
        "button_diameter",
        "button_protrusion",
        "button_spacing",
        "adjacent_button",
        "travel",
        "trigger",
        "spring",
        "damping",
        "ground_friction",
        "surface_friction",
        "button_friction",
        "surface_length",
        "surface_half_width",
        "timestep",
    )
    return all(scene[name] == reference[name] for name in names)


class ConfigurationBank:
    def __init__(self, scene_settings, results=None, *, brace_only=False):
        self.scene_settings = scene_settings
        self.brace_only = brace_only
        self.results = {} if results is None else results

    def query(self, key, *, require_hold=False):
        """Return a candidate for the exact task, or None. No pose interpolation."""
        result = self.results.get(key)
        if result is None:
            return None
        ordered = sorted(
            result.candidates, key=lambda x: (not x.physics_hold_valid, x.quality_score)
        )
        return next(
            (
                candidate
                for candidate in ordered
                if candidate.physics_hold_valid or not require_hold
            ),
            None,
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "scene": self.scene_settings,
            "brace_only": self.brace_only,
            "tasks": [
                {"key": asdict(key), **asdict(result)}
                for key, result in sorted(self.results.items())
            ],
        }

        def arrays(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            raise TypeError(f"Unsupported bank object {type(value)}")

        data = json.dumps(payload, default=arrays, allow_nan=False, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = path.read_bytes()
        payload = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
        if payload["schema"] != 1:
            raise ValueError("Unsupported support bank schema")
        results = {}
        for row in payload["tasks"]:
            key = TaskKey(**row.pop("key"))
            candidates = [
                {k: np.asarray(v) if isinstance(v, list) else v for k, v in p.items()}
                for p in row.pop("candidates")
            ]
            results[key] = SolveResult([SupportConfiguration(**c) for c in candidates], **row)
        return cls(payload["scene"], results, brace_only=payload.get("brace_only", False))

    def summary(self):
        results = [r for key, r in self.results.items() if not key.auxiliary]
        times = np.array([r.solve_time_ms for r in results])
        all_counts = sum(r.candidate_count for r in results)
        return {
            "nominal_tasks": len(results),
            "nominal_successes": sum(r.valid for r in results),
            "nominal_success_rate": sum(r.valid for r in results) / max(1, len(results)),
            "auxiliary_tasks": sum(k.auxiliary for k in self.results),
            "auxiliary_successes": sum(r.valid for k, r in self.results.items() if k.auxiliary),
            "solve_ms": dict(
                zip(
                    ("mean", "median", "p95", "maximum"),
                    (
                        float(times.mean()),
                        float(np.median(times)),
                        float(np.percentile(times, 95)),
                        float(times.max()),
                    ),
                    strict=True,
                )
            )
            if len(times)
            else {},
            "candidate_mean": all_counts / max(1, len(results)),
            "ik_pass_rate": sum(r.ik_pass_count for r in results) / max(1, all_counts),
            "qp_calls": sum(r.qp_calls for r in results),
            "qp_calls_mean": sum(r.qp_calls for r in results) / max(1, len(results)),
            "coverage": {
                str(slope): {
                    f"{distance:.2f}": [sum(r.valid for r in rows), len(rows)]
                    for distance in sorted({k.distance for k in self.results if not k.auxiliary})
                    if (
                        rows := [
                            r
                            for k, r in self.results.items()
                            if not k.auxiliary and k.slope == slope and k.distance == distance
                        ]
                    )
                }
                for slope in sorted({k.slope for k in self.results if not k.auxiliary})
            },
        }


def compile_bank(config, source, *, representative=False, brace_only=False):
    c = config["curriculum"]
    if representative:
        slopes = c["slopes"]
        distances = c["button_surface_distances"]
        demo_slopes = dict.fromkeys((slopes[0], slopes[len(slopes) // 2], slopes[-1]))
        demo_distances = dict.fromkeys((distances[0], c["nominal_surface_distance"], distances[-1]))
        keys = [TaskKey(s, h, 0.0, "FL") for s, h in product(demo_slopes, demo_distances)]
    else:
        keys = [
            TaskKey(*key)
            for key in product(
                c["slopes"],
                c["button_surface_distances"],
                c["lateral_offsets"],
                c["manipulation_legs"],
            )
        ]
        keys += [
            TaskKey(s, h, 0.0, leg, True)
            for s, distances in c["auxiliary_distances"].items()
            for h, leg in product(distances, c["manipulation_legs"])
        ]
    bank = ConfigurationBank(config["scene"].copy(), brace_only=brace_only)
    start = perf_counter()
    for key in keys:
        scene = scene_for(config, source, key)
        bank.results[key] = solve(scene, key.leg, brace_only=brace_only)
    return bank, perf_counter() - start
