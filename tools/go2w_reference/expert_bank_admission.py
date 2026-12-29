"""Fail-closed admission for V9 expert-reference training and a JSON data audit."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


LEG_ORDER = ("FL", "FR", "RL", "RR")
JOINT_ORDER = tuple(f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in ("hip", "thigh", "calf"))
WHEEL_ORDER = tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER)
SHAPES = {
    "time": (), "command": (3,), "base_pos": (3,), "base_quat": (4,), "base_lin_vel": (3,),
    "base_ang_vel": (3,), "leg_q": (12,), "leg_qd": (12,), "wheel_q": (4,), "wheel_qd": (4,),
    "wheel_center_fk": (4, 3), "contact_mask": (4,), "wheel_rate_valid": (4,), "motion_phase": (4,),
}


def expected_commands():
    grid = {(0, 0, 0): "standing"}
    for axis, start, stop, category in [(0, -50, 100, "forward_backward"),
                                       (1, -40, 40, "lateral"), (2, -100, 100, "yaw")]:
        for i in range(start, stop + 1):
            if i:
                key = [0, 0, 0]
                key[axis] = i
                grid[tuple(key)] = category
    return grid


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_manifest(root, manifest, *, full_grid, check_arrays=False):
    expected = expected_commands()
    issues, coverage, stats = [], {}, []
    active = manifest.get("motions", [])
    supported_format = manifest.get("format") in (
        "go2w_validated_reference",
        "go2w_mpc_wbc_reference",
    )
    if not supported_format:
        issues.append("expected a validated Go2W reference bank manifest")
    if manifest.get("format") == "go2w_validated_reference":
        if (manifest.get("validation_level") != "physics_verified_subset"
                or manifest.get("physics_validated") is not True):
            issues.append("expected a V9 physically verified bank manifest")
    elif (manifest.get("validation_level") != "mpc_wbc_physical_expert"
          or manifest.get("expert_physical_validated") is not True):
        issues.append("expected an MPC-WBC physically recorded expert bank")
    if manifest.get("dt") != .02 or manifest.get("quaternion_order") != "wxyz":
        issues.append("expected a 50 Hz bank and wxyz quaternions")
    names = lambda key: tuple(name.removeprefix("robot/") for name in manifest.get(key, []))
    if (tuple(manifest.get("wheel_order", [])) != LEG_ORDER
            or names("leg_joint_names") != JOINT_ORDER or names("wheel_joint_names") != WHEEL_ORDER):
        issues.append("joint or wheel order disagrees with the V9 actuator contract")
    ids = set()
    for row in active:
        name = row.get("motion_id")
        command = np.asarray(row.get("nominal_command", []), dtype=float)
        if (command.shape != (3,) or not np.isfinite(command).all()
                or not np.allclose(command * 100, np.rint(command * 100), atol=1.e-5, rtol=0.)):
            issues.append(f"{name}: invalid nominal command")
            continue
        key = tuple(np.rint(command * 100).astype(int))
        if key in coverage or name in ids or expected.get(key) != row.get("motion_category"):
            issues.append(f"{name}: duplicate or unexpected grid entry")
            continue
        ids.add(name)
        val = row.get("validation", {})
        required_validation = ("kinematic_passed", "physics_passed")
        if manifest.get("format") == "go2w_mpc_wbc_reference":
            valid_physical = val.get("reference_physical_passed") is True
        else:
            valid_physical = val.get("actuator_contract_verified") is True
        if (row.get("quality_status") != "qualified"
                or not all(val.get(k) is True for k in required_validation)
                or not valid_physical
                or row.get("source", {}).get("type") not in ("mpc_wbc_physical", "mpc_informed_generator")):
            issues.append(f"{name}: missing per-motion V9 admission evidence")
            continue
        path = (root / row.get("file_path", "")).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or sha256(path) != val.get("reference_sha256"):
            issues.append(f"{name}: missing clip or evidence hash mismatch")
            continue
        if check_arrays:
            try:
                with np.load(path, allow_pickle=False) as payload:
                    frames = row["frame_count"]
                    for field, shape in SHAPES.items():
                        value = payload[field]
                        if value.shape != (frames, *shape) or not np.isfinite(value).all():
                            raise ValueError(f"invalid shape or value in {field}")
                    if (frames < 33 or not np.allclose(payload["time"], .02*np.arange(frames), atol=1.e-7, rtol=0.)
                            or not np.isclose(row["duration"], payload["time"][-1], atol=1.e-6)
                            or not np.allclose(np.linalg.norm(payload["base_quat"], axis=-1), 1., atol=2.e-6, rtol=0.)
                            or not np.isin(payload["motion_phase"], [0, 1, 2]).all()
                            or np.any(payload["wheel_rate_valid"] & ~payload["contact_mask"])):
                        raise ValueError("invalid duration, data clock, quaternion or support labels")
                    task = payload["command"]
                    active_axis = int(np.argmax(np.abs(command)))
                    if (np.any(np.abs(task) > np.abs(command) + 2.e-6)
                            or np.any(task * command < -1.e-7)
                            or not np.isclose(task[[0, -1]], 0., atol=.004, rtol=0.).all()):
                        raise ValueError("invalid start/stop or command envelope")
                    steady = np.all(np.isclose(task, command, atol=1.e-6, rtol=0.), axis=1)
                    q = payload["base_quat"]
                    yaw = np.arctan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
                    v = payload["base_lin_vel"]
                    heading = np.column_stack((np.cos(yaw)*v[:, 0]+np.sin(yaw)*v[:, 1],
                                               -np.sin(yaw)*v[:, 0]+np.cos(yaw)*v[:, 1],
                                               np.gradient(np.unwrap(yaw), .02)))
                    if not steady.any():
                        raise ValueError("missing nominal-speed plateau")
                    stats.append({"motion": name, "frames": frames, "support_4_frames": int(
                        np.count_nonzero(payload["contact_mask"].all(-1))),
                        "plateau_frames": int(steady.sum()), "axis": active_axis,
                        "measured_reference_plateau_mean": heading[steady].mean(0).tolist(),
                        "terminal_mean_abs_twist": np.abs(heading[-10:].mean(0)).tolist(),
                        "source": row["source"]["type"]})
            except (ValueError, TypeError, KeyError, OSError) as error:
                issues.append(f"{name}: {error}")
                continue
        coverage[key] = name
    missing = sorted(set(expected) - coverage.keys())
    if full_grid and missing:
        issues.append(f"{len(missing)} of 431 required commands lack accepted V9 physics evidence")
    return dict(passed=not issues, full_grid_required=full_grid, available_verified=len(coverage),
                categories=dict(Counter(expected[key] for key in coverage)),
                missing_by_category=dict(Counter(expected[key] for key in missing)),
                motion_count=len(active), missing_commands=[[i / 100 for i in key] for key in missing],
                issues=issues, clip_measurements=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest_path = args.bank / "manifest.json" if args.bank.is_dir() else args.bank
    record = validate_manifest(manifest_path.parent, json.loads(manifest_path.read_text()),
                               full_grid=True, check_arrays=True)
    result = dict(manifest=str(manifest_path.resolve()), manifest_sha256=sha256(manifest_path), **record)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({name: result[name] for name in ("passed", "available_verified", "missing_by_category", "issues")})
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
