"""Audit the author's V7 blind checkpoints in their unmodified native simulator."""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from group_meeting_rollouts import sha

SHA = "9d15569a8e7d688eda27b3ed2ae14315ea90bbd2"
WEIGHTS = {
    20000: {
        "onnx": "142b701063038290890cabd8280d5900f9108d6c0b81c214062b7684056744e8",
        "pt": "7400b86b798732992c8b8939d98da41a603122962ddfd0362b7e481ea7d3c375",
        "json": "3317fc631c71b1acad6a447ced85496f986dfa2eb53950e0371cd433cb452921",
    },
    40000: {
        "onnx": "262748750da3d306892cd621408cf96304b333133edacd3f219af4735c41c13d",
        "pt": "a24535ad340b48f2d2732a003f08ec94b7c9ff8cf906b388efa4f717e672ad63",
        "json": "265f5ace9882b5dc1792683ed9340f863ad44a64360244b188969af3c9eaf8b6",
    },
}
# Fixed before running either candidate. Forward progress on the native course
# is measured using its actual wheel positions, not the V8 passing predicate.
CASES = (
    ("stand", "flat", 0, (0.0, 0.0, 0.0), 8.0),
    ("forward", "flat", 0, (0.35, 0.0, 0.0), 8.0),
    ("backward", "flat", 0, (-0.25, 0.0, 0.0), 8.0),
    ("lateral", "flat", 0, (0.0, 0.18, 0.0), 8.0),
    ("yaw", "flat", 0, (0.0, 0.0, 0.45), 8.0),
    ("stairs", "up", 5, (0.25, 0.0, 0.0), 24.0),
    ("slope", "slope", 2, (0.35, 0.0, 0.0), 16.0),
    ("rubble", "rubble", 2, (0.35, 0.0, 0.0), 16.0),
)
RULE = "Maximize stable completed cases with obstacle progress (all wheels beyond x=2.5m for stairs, base x>=3m for slope/rubble), then minimize mean normalized three-axis steady tracking RMSE over stand/flat cases, then prefer 40000. Stability requires upright gravity z<-0.5 and base height>0.16m throughout."


def paths(reference, step):
    base = reference / "logs" / f"go2w_terrain_v7_{step}" / f"model_{step}"
    result = {k: base.with_suffix("." + k) for k in WEIGHTS[step]}
    for k, path in result.items():
        if sha(path) != WEIGHTS[step][k]:
            raise ValueError(f"Unexpected weight: {path}")
    return result


def native_case(sim2sim, source, actor, case, out):
    name, terrain, level, command, duration = case
    states, observations, actions = [], [], []
    native_step, native_session = mujoco.mj_step, ort.InferenceSession
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = native_session(str(source), sess_options=opts, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].name == "proprioception"
    assert session.get_inputs()[0].shape == ["batch", 245]
    assert session.get_outputs()[0].shape == ["batch", 16]

    class Capture:
        def run(self, names, feeds):
            output = session.run(names, feeds)
            observations.append(feeds["proprioception"][0].copy())
            actions.append(output[0][0].copy())
            return output

    count = 0

    def step(model, data):
        nonlocal count
        native_step(model, data)
        count += 1
        if count % 4:
            return
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, data.qpos[3:7])
        rot = rot.reshape(3, 3)
        # Use joint positions and wheel centers from the actual simulation.
        wheel_x = [data.xpos[model.body(f"{leg}_wheel_link").id, 0] for leg in sim2sim.LEGS]
        states.append(
            np.r_[data.qpos[:3], (rot.T @ data.qvel[:3])[:2], data.qvel[5], rot[2, 2], min(wheel_x)]
        )

    old_argv = sys.argv
    try:
        mujoco.mj_step = step
        ort.InferenceSession = lambda *args, **kwargs: Capture()
        sys.argv = [
            "play_blind_gui.py",
            "--onnx",
            str(source),
            "--headless",
            "--steps",
            str(round(duration / 0.02)),
            "--terrain-kind",
            terrain,
            "--terrain-level",
            str(level),
            "--vx",
            str(command[0]),
            "--vy",
            str(command[1]),
            "--yaw",
            str(command[2]),
        ]
        sim2sim.main(vision=False)
    finally:
        sys.argv = old_argv
        mujoco.mj_step, ort.InferenceSession = native_step, native_session
    state, obs, raw = np.asarray(states), np.asarray(observations), np.asarray(actions)
    assert all(np.isfinite(a).all() for a in (state, obs, raw))
    with torch.no_grad():
        pt = actor(torch.from_numpy(obs)).numpy()
    diff = np.abs(pt - raw)
    np.testing.assert_allclose(pt, raw, atol=2e-5, rtol=1e-4)
    stable = bool((state[:, 6] > 0.5).all() and (state[:, 2] > 0.16).all())
    progress = (
        state[:, 7].max() > 2.5
        if terrain == "up"
        else state[:, 0].max() >= 3.0
        if terrain in ("slope", "rubble")
        else True
    )
    rmse = np.sqrt(np.mean((state[-250:, 3:6] - command) ** 2, 0))
    np.savez_compressed(out, state=state, observation=obs, action=raw, command=command)
    return dict(
        case=name,
        terrain=terrain,
        command=command,
        duration_s=duration,
        stable=stable,
        completed=bool(stable and progress),
        final_xyz=state[-1, :3].tolist(),
        forward_progress_m=float(state[:, 0].max()),
        min_wheel_x_max_m=float(state[:, 7].max()),
        rmse=rmse.tolist(),
        last_5s_mean=state[-250:, 3:6].mean(0).tolist(),
        pt_onnx_max_abs=float(diff.max()),
        pt_onnx_mean_abs=float(diff.mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path[:0] = [str(reference), str(reference / "scripts/onnx")]
    import sim2sim
    from go2w_supermimic.core.policy import load_actor

    torch.set_num_threads(1)
    out = args.output / "data"
    rule_path = out / "policy_selection_rule.json"
    rule_path.write_text(json.dumps(dict(rule=RULE, cases=CASES), indent=2) + "\n")
    candidates = []
    for step in WEIGHTS:
        source = paths(reference, step)
        ckpt = torch.load(source["pt"], map_location="cpu", weights_only=True)
        actor = load_actor(ckpt, "cpu")
        meta = json.loads(source["json"].read_text())
        assert meta["history"] == 5 and not meta["actor_wheel_vel"] and meta["dt"] == 0.02
        assert (
            meta["env_action_order"] == list(range(16)) and meta["config"]["terrain_revision"] == 7
        )
        rows = [
            native_case(
                sim2sim,
                source["onnx"],
                actor,
                case,
                out / "raw_rollouts" / f"native_{step}_{case[0]}.npz",
            )
            for case in CASES
        ]
        score = float(
            np.mean(
                [
                    np.mean(np.array(r["rmse"]) / [0.35, 0.18, 0.45])
                    for r in rows
                    if r["terrain"] == "flat"
                ]
            )
        )
        result = dict(
            step=step,
            paths={k: str(v) for k, v in source.items()},
            sha256=WEIGHTS[step],
            metadata=meta,
            command_stage=ckpt["curriculum_state"]["stage"],
            rows=rows,
            completed_count=sum(r["completed"] for r in rows),
            normalized_flat_rmse=score,
        )
        candidates.append(result)
        print(step, result["completed_count"], score, flush=True)
    selected = max(
        candidates, key=lambda r: (r["completed_count"], -r["normalized_flat_rmse"], r["step"])
    )
    (out / "policy_selection.json").write_text(
        json.dumps(
            dict(
                rule=RULE, source_commit=SHA, candidates=candidates, selected_step=selected["step"]
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
