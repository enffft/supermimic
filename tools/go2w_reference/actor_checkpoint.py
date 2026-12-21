"""Migrate Go2W Actor weights or export a schema-tagged Go2W ONNX Actor."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import torch
from reference_source import aligned_source


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def migrate(checkpoint, source_path, destination):
    from go2w_supermimic.core.policy import (
        Actor,
        actor_feature_indices,
        actor_observation_schema,
        load_actor,
    )

    source = load_actor(checkpoint)
    if source.actor_wheel_vel:
        raise ValueError("Expansion requires a legacy Actor without wheel observations")
    expanded = Actor(source.history, source.hidden, actor_wheel_vel=True)
    keep, wheel = actor_feature_indices(source.history)
    state = {key: value.clone() for key, value in checkpoint["actor"].items()}
    expanded_state = expanded.state_dict()
    for name in ("net.0.weight", "norm.mean", "norm.var"):
        value = expanded_state[name]
        value[..., keep] = state[name]
        if name == "net.0.weight":
            value[:, wheel] = 0.
        state[name] = value
    expanded.load_state_dict(state)
    header = ("format", "step", "history", "actor_hidden", "env_action_order", "dt", "logical_actor_iteration")
    candidate = {key: checkpoint[key] for key in header if key in checkpoint}
    candidate.update(
        actor=expanded.state_dict(), actor_wheel_vel=True,
        observation_schema=actor_observation_schema(source.history, True),
        config={**checkpoint["config"], "actor_observe_wheel_velocity": True},
        initialization={"kind": "actor_warm_start", "source_sha256": sha256(source_path),
                        "source": str(source_path.resolve()), "actor_optimizer": "new",
                        "old_feature_indices": keep, "wheel_feature_indices": wheel},
    )
    with destination.open("xb") as stream:
        torch.save(candidate, stream)
    print(f"Saved Actor warm start {destination} with SHA256 {sha256(destination)}.")


def export(checkpoint, source_path, destination):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from go2w_supermimic.core.policy import actor_observation_schema, load_actor
    from go2w_supermimic.robot.config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES

    actor = load_actor(checkpoint)
    if checkpoint.get("actor_input_schema") == "v9_motion_270":
        return export_recurrent(checkpoint, source_path, destination, actor)
    generator = torch.Generator().manual_seed(2026)
    example = torch.randn(4, actor.net[0].in_features, generator=generator)
    data = io.BytesIO()
    torch.onnx.export(actor, example, data, input_names=["obs"], output_names=["actions"], opset_version=17,
                      dynamo=False, dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}})
    model = onnx.load_model_from_string(data.getvalue())
    onnx.helper.set_model_props(model, {
        "observation_schema": json.dumps(actor_observation_schema(actor.history, actor.actor_wheel_vel)),
        "checkpoint_sha256": sha256(source_path),
        "action_joint_names": ",".join(LEG_JOINT_NAMES + WHEEL_JOINT_NAMES),
        "control_period_s": str(checkpoint["dt"]),
    })
    onnx.checker.check_model(model)
    model_bytes = model.SerializeToString()
    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    output, = session.run(["actions"], {"obs": example.numpy()})
    expected = actor(example).detach().numpy()
    np.testing.assert_allclose(output, expected, rtol=1.e-4, atol=2.e-6)
    with destination.open("xb") as stream:
        stream.write(model_bytes)
    print(f"Exported {destination}. ORT maximum action difference {np.max(np.abs(output - expected)):.3g}.")


def export_recurrent(checkpoint, source_path, destination, actor):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from go2w_supermimic.core.motion_estimator import MotionEstimator, RecurrentPolicy, STATE_SCHEMA
    from go2w_supermimic.robot.config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES

    estimator = MotionEstimator(checkpoint["motion_estimator_config"])
    estimator.load_state_dict(checkpoint["motion_estimator_state_dict"])
    policy = RecurrentPolicy(actor, estimator).eval()
    history = torch.zeros(4, 265)
    history[:, 15:30] = torch.tensor([0., 0., -1.]).repeat(5)
    state = estimator.initial(history)
    reset = torch.ones(4, dtype=torch.bool)
    inputs = ["history", "recurrent", "reset"]
    outputs = ["actions", "next_recurrent"]
    data = io.BytesIO()
    torch.onnx.export(policy, (history, state, reset), data, input_names=inputs, output_names=outputs,
                      opset_version=17, dynamo=False,
                      dynamic_axes={name: {0: "batch"} for name in inputs + outputs})
    model = onnx.load_model_from_string(data.getvalue())
    onnx.helper.set_model_props(model, {
        "actor_input_schema": "v9_motion_270",
        "observation_schema": json.dumps(checkpoint["observation_schema"]),
        "recurrent_state_schema": json.dumps(STATE_SCHEMA),
        "motion_estimator_config": json.dumps(checkpoint["motion_estimator_config"]),
        "checkpoint_sha256": sha256(source_path),
        "action_joint_names": ",".join(LEG_JOINT_NAMES + WHEEL_JOINT_NAMES),
        "control_period_s": str(checkpoint["dt"]),
    })
    onnx.checker.check_model(model)
    model_bytes = model.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(2026)
    runtime_state = state.numpy()
    maximum = 0.
    with torch.no_grad():
        for t in range(12):
            history = torch.randn(4, 265, generator=generator) * .1
            history[:, 15:30] = torch.tensor([0., 0., -1.]).repeat(5)
            if t in (4, 5):
                history[:, -3:] = 0.
            reset = torch.tensor([t == 0, t == 6, t == 0, False])
            expected, state = policy(history, state, reset)
            result, runtime_state = session.run(outputs, dict(history=history.numpy(),
                                                   recurrent=runtime_state, reset=reset.numpy()))
            np.testing.assert_allclose(result, expected.numpy(), atol=3e-6, rtol=1e-4)
            np.testing.assert_allclose(runtime_state, state.numpy(), atol=3e-6, rtol=1e-4)
            maximum = max(maximum, float(np.max(np.abs(result-expected.numpy()))))
    with destination.open("xb") as stream:
        stream.write(model_bytes)
    print(f"Exported recurrent policy {destination}, 12-step ORT action max error {maximum:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("migrate", "export"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    motion_config = Path(__file__).with_name("motion_estimation_config.json") if checkpoint.get("actor_input_schema") == "v9_motion_270" else None
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=Path(__file__).with_name("precision_optimization_config.json"),
                        motion_estimation_config=motion_config) as source:
        sys.path.insert(0, str(source))
        operation = migrate if args.operation == "migrate" else export
        operation(checkpoint, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
