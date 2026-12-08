"""Deterministic bottle layouts and explicit orientation and height strata."""

import numpy as np

from tools.ball_collection.navigation import heading

ORIENTATIONS = ("upright", "lying")
TABLE_LEVELS = ("low", "middle", "high")
TABLE_TRANSFERS = ("low_to_high", "high_to_low", "approximately_equal")


def sample_layout(task, seed, config, *, orientation=None, stratum=None):
    rng = np.random.default_rng(seed)
    _, source_kind, _, target_kind = task.split("_")
    floor_source = source_kind == "floor"
    floor_target = target_kind == "floor"
    options = config["randomization"]
    heights = options["table"]["height_bands_m"]

    def sample_height(level):
        return float(rng.uniform(*heights[level]))

    if orientation is None:
        orientation = "lying" if floor_source and rng.random() < options["source_orientation"]["lying_probability"] else "upright"
    if orientation not in ORIENTATIONS or (not floor_source and orientation == "lying"):
        raise ValueError(f"Invalid source orientation {orientation!r} for {task}")
    if floor_source and floor_target:
        source_height, target_height, stratum = 0., 0., "floor"
    elif floor_source or floor_target:
        stratum = stratum or rng.choice(TABLE_LEVELS).item()
        level = sample_height(stratum)
        source_height, target_height = (0., level) if floor_source else (level, 0.)
    else:
        stratum = stratum or rng.choice(TABLE_TRANSFERS).item()
        rules = options["height_transfer"][stratum]
        if stratum == "approximately_equal":
            source_height = sample_height(rng.choice(TABLE_LEVELS).item())
            span = rules["max_height_difference_m"]
            target_height = float(np.clip(source_height + rng.uniform(-span, span), heights["low"][0], heights["high"][1]))
        else:
            low, high = sample_height("low"), sample_height("high")
            if high - low < rules["min_height_difference_m"]:
                raise ValueError("Configured height bands cannot guarantee the requested tabletop height gap")
            source_height, target_height = (low, high) if stratum == "low_to_high" else (high, low)

    config_robot, layout = options["robot"], options["layout"]
    initial = rng.uniform(*config_robot["initial_xy_offset_m"], size=2)
    initial_yaw = float(rng.uniform(*config_robot["initial_yaw_rad"]))
    source_yaw = float(rng.uniform(-np.pi, np.pi))
    side = heading(source_yaw + np.pi / 2)
    source_xy = (rng.uniform(*layout["source_distance_m"]) * heading(source_yaw)
                 + rng.uniform(*layout["source_lateral_m"]) * side)
    if floor_source and orientation == "upright":
        source_yaw = float(np.arctan2(*(source_xy - initial)[::-1]))
    bearing = source_yaw + rng.choice([-1., 1.]) * rng.uniform(*layout["transfer_bearing_rad"])
    target_xy = source_xy + rng.uniform(*layout["source_to_target_distance_m"]) * heading(bearing)
    # Face the nominal loaded approach direction. The actual transport yaw
    # is calculated from the recovered base and audited against the table.
    stand_off = .52 if orientation == "lying" else .66
    transport = target_xy - (source_xy - stand_off * heading(source_yaw))
    target_yaw = float(np.arctan2(transport[1], transport[0]) + rng.uniform(*layout["target_yaw_jitter_rad"]))
    return dict(start_xy=initial.tolist(), start_yaw_rad=initial_yaw, height_transfer_type=stratum,
                source=dict(xy=source_xy.tolist(), height_m=source_height, orientation=orientation,
                            grasp_yaw_rad=source_yaw, table_yaw_rad=source_yaw,
                            bottle_inset_m=float(rng.uniform(*layout["source_inset_m"]))),
                target=dict(xy=target_xy.tolist(), height_m=target_height, table_yaw_rad=target_yaw,
                            bottle_inset_m=float(rng.uniform(*layout["target_inset_m"]))))
