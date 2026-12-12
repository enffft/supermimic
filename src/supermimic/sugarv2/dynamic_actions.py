"""Fixed first-frame action coordinates for the direct-output M1 Teacher."""

import json

import mujoco
import numpy as np
import torch

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import WHEELS, motor_envelope
from supermimic.sugarv2.dynamic_reference import POSITION_JOINTS, VELOCITIES

POSE_TOLERANCE = 1e-5


@torch.no_grad()
def initialize_jaw_residual(actor, optimizer):
    """Retain the shared Adam step and clear only moments for the changed action row."""
    head = actor.actor.net[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != 23 or head.bias is None:
        raise ValueError("Expected a linear 23-action head with bias")
    for param in (head.weight, head.bias):
        param[-1].zero_()
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in optimizer.state.get(param, {}):
                optimizer.state[param][key][-1].zero_()


def read_action_definition(path):
    if path.suffix == ".pt":
        saved = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        metadata = saved.get("metadata", saved)
        definition = metadata.get("action_definition")
    else:
        raw = json.loads(path.read_text())
        definition = raw.get("action_definition", raw)
    if not isinstance(definition, dict) or "action_scale" not in definition:
        raise ValueError(f"{path}: expected an explicit motor action definition")
    return definition


def actuator_limits(model):
    lower, upper = [], []
    for index, name in enumerate(M1_JOINTS):
        joint = model.joint(f"robot/{name}")
        actuator = np.flatnonzero(model.actuator_trnid[:, 0] == joint.id).item()
        lo, hi = (-np.inf, np.inf)
        if index not in WHEELS and joint.limited[0]:
            lo, hi = joint.range
        if model.actuator_ctrllimited[actuator]:
            a, b = model.actuator_ctrlrange[actuator]
            lo, hi = max(lo, a), min(hi, b)
        lower.append(float(lo))
        upper.append(float(hi))
    return lower, upper


def ranges(refs):
    lo = np.min([ref.joints[:, :22].min(0) for ref in refs], axis=0)
    hi = np.max([ref.joints[:, :22].max(0) for ref in refs], axis=0)
    return lo, hi


def action_definition(refs, scene, birth=None):
    """Use a verified first frame verbatim, apart from floating point zero."""
    first = refs[0] if birth is None else birth
    default = first.joints[0, :22].copy()
    position = list(POSITION_JOINTS)
    spread = np.max(np.abs(np.stack([ref.joints[0, position] for ref in refs]) - default[position]))
    if birth is None and spread > POSE_TOLERANCE:
        raise ValueError("Birth poses differ. Supply --birth-reference with a verified M1 birth pose.")
    default[np.abs(default) < POSE_TOLERANCE] = 0.
    lo, hi = ranges(refs)
    lower, upper = actuator_limits(mujoco.MjModel.from_xml_path(str(scene)))
    lower, upper = np.asarray(lower), np.asarray(upper)
    offset = np.maximum(default - lo, hi - default)
    # Small reserve for feedback and online variation, capped at the useful physical range.
    margin = np.clip(.1 * offset, .035, .15)
    scale = np.minimum(offset + margin, np.maximum(default - lower, upper - default))
    default[list(WHEELS)] = 0.
    scale[list(WHEELS)] = 9.
    lower[list(WHEELS)] = np.maximum(lower[list(WHEELS)], -9.)
    upper[list(WHEELS)] = np.minimum(upper[list(WHEELS)], 9.)
    if np.any((default < lower - POSE_TOLERANCE) | (default > upper + POSE_TOLERANCE) | (scale <= 0.)):
        raise ValueError("Birth pose or zero wheel target is outside the physical actuator limits")
    observation_center, observation_scale = motor_envelope(refs)
    definition = dict(action_default_position=default.tolist(), action_scale=scale.tolist(),
                      action_lower=lower.tolist(), action_upper=upper.tolist(),
                      observation_position_center=list(observation_center),
                      observation_position_scale=list(observation_scale),
                      birth_reference=str(first.path.resolve()), birth_max_deviation_rad=float(spread))
    for ref in refs:
        if reason := incompatibility(ref, definition):
            raise ValueError(f"{ref.path}: {reason}")
    return definition


def incompatibility(ref, definition):
    """Compatibility check for initial and online assets, in physical command units."""
    position = list(POSITION_JOINTS)
    lo, hi = ranges([ref])
    default, scale, lower, upper = (
        np.asarray(definition[key]) for key in ("action_default_position", "action_scale", "action_lower", "action_upper")
    )
    low, high = np.maximum(default - scale, lower), np.minimum(default + scale, upper)
    outside = (lo[position] < low[position] - POSE_TOLERANCE) | (hi[position] > high[position] + POSE_TOLERANCE)
    if outside.any():
        return "position action envelope: " + ", ".join(M1_JOINTS[i] for i in np.asarray(position)[outside])
    wheel = list(WHEELS)
    speed = ref.frames[:, VELOCITIES][:, wheel]
    if np.any((speed < low[wheel] - POSE_TOLERANCE) | (speed > high[wheel] + POSE_TOLERANCE)):
        return "wheel speed action envelope"
    return None


def motor_coordinates(meta):
    if "action_default_position" in meta:
        return meta["action_default_position"], meta["action_scale"]
    return meta["center"], meta["scale"]


def residual_action_definition(definition):
    """Freeze a symmetric normalization about the audited birth pose."""
    center, scale = map(np.asarray, motor_coordinates(definition))
    lower, upper = (np.asarray(definition[key]) for key in ("action_lower", "action_upper"))
    if not np.isfinite([lower, upper]).all():
        raise ValueError("Full reference residual requires finite motor safety limits")
    return {**definition, "action_scale": np.maximum(scale, np.maximum(center - lower, upper - center)).tolist()}


def observation_coordinates(meta):
    if "observation_position_center" in meta:
        return meta["observation_position_center"], meta["observation_position_scale"]
    return motor_coordinates(meta)


def install_limits(lane, meta):
    if "action_lower" in meta:
        lane.lower.copy_(torch.as_tensor(meta["action_lower"]))
        lane.upper.copy_(torch.as_tensor(meta["action_upper"]))


def action_report(refs, definition):
    lo, hi = ranges(refs)
    center, scale = map(np.asarray, motor_coordinates(definition))
    old_center, old_scale = observation_coordinates(definition)
    lower, upper = np.asarray(definition["action_lower"]), np.asarray(definition["action_upper"])
    negative, positive = np.maximum(center - scale, lower), np.minimum(center + scale, upper)
    coverage = np.zeros_like(center)
    for ref in refs:
        q = ref.joints[:, :22]
        coverage += ((q >= negative - POSE_TOLERANCE) & (q <= positive + POSE_TOLERANCE)).sum(0)
    coverage /= sum(len(ref.frames) for ref in refs)
    rows = [dict(joint_name=M1_JOINTS[i], q_default=center[i], old_default=old_center[i], old_scale=old_scale[i],
                 reference_min=float(lo[i]), reference_max=float(hi[i]), action_scale=scale[i],
                 negative_target_limit=negative[i], positive_target_limit=positive[i],
                 joint_physical_limit=[lower[i], upper[i]], coverage=coverage[i],
                 reference_action_min=(lo[i] - center[i]) / scale[i],
                 reference_action_max=(hi[i] - center[i]) / scale[i],
                 clipped_action_fraction=1. - (positive[i] - negative[i]) / (2. * scale[i]))
            for i in POSITION_JOINTS]
    return dict(references=len(refs), frames=sum(len(ref.frames) for ref in refs), joints=rows,
                zero_jaw_m=.5 * JAW_TRAVEL,
                initial_jaw_m=[float(min(r.joints[0, -2:].min() for r in refs)),
                               float(max(r.joints[0, -2:].max() for r in refs))],
                birth_reference=definition["birth_reference"], birth_max_deviation_rad=definition["birth_max_deviation_rad"])
