"""Fit matched Student priors and evaluate the local diagnostic."""

import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import matplotlib
import numpy as np
import torch
from m1_student_local_physics import rollout, target_clearance
from render_m1_tracking_comparison import render
from summarize_m1_student_rotation import support

from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import imitation_loss, warm_start_student
from supermimic.sugarv2.student_dagger_train import save_student

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ("history", "task", "command", "teacher_latent", "teacher_motion")
STAGES = (0, 500, 1500, 3000)
WEIGHTS = {"A": 0.1, "B": 0.0}
LR = 1e-4
BATCH = 512


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def read_data(folder):
    manifest = json.loads((folder / "dataset_manifest.json").read_text())
    for stem in ("dataset", "cases"):
        if digest(folder / f"{stem}.pt") != manifest[f"{stem}_sha256"]:
            raise ValueError(f"Frozen diagnostic {stem} has changed")
    return load(folder / "dataset.pt"), load(folder / "cases.pt"), manifest


def make_schedule(data, seed):
    rng = torch.Generator().manual_seed(seed)
    groups = []
    for serial in data["snapshot_id"].unique().tolist():
        for source in (0, 1):
            mask = (data["snapshot_id"] == serial) & (data["source"] == source)
            rows = mask.nonzero().flatten()
            first = (mask & data["first_swing"]).nonzero().flatten()
            groups.append((rows, first))
    schedule = torch.empty(STAGES[-1], BATCH, dtype=torch.long)
    slots = torch.arange(BATCH)
    for i, row in enumerate(schedule):
        offset = (slots + i) % len(groups)
        for g, (rows, first) in enumerate(groups):
            assigned = slots[offset == g]
            count = len(assigned)
            emphasized = round(0.30 * count) if len(first) else 0
            row[assigned[:emphasized]] = (
                first[torch.randint(len(first), (emphasized,), generator=rng)]
                if emphasized
                else first[:0]
            )
            row[assigned[emphasized:]] = rows[
                torch.randint(len(rows), (count - emphasized,), generator=rng)
            ]
        row.copy_(row[torch.randperm(BATCH, generator=rng)])
    return schedule


@torch.inference_mode()
def fit_metrics(model, data, *, per_case=False):
    latent, motion, _ = model(*(data[key] for key in LABELS[:3]))
    delta = motion - data["teacher_motion"]
    normalized = delta / (model.decoder.action_upper - model.decoder.action_lower)
    latent_mse = (latent - data["teacher_latent"]).square().mean(-1)
    action = torch.stack(
        [
            normalized[:, list(ACTION_GROUPS[group])].square().mean(-1)
            for group in ("leg", "wheel", "arm")
        ]
    ).mean(0)
    squared = {
        group: delta[:, list(ACTION_GROUPS[group])].square().mean(-1)
        for group in ("leg", "wheel", "arm")
    }

    def stats(mask):
        first = data["first_swing"] & mask
        return {
            "rows": int(mask.sum()),
            "normalized_action_loss": float(action[mask].mean()),
            **{
                f"{group}_rmse": float(error[mask].mean().sqrt())
                for group, error in squared.items()
            },
            "latent_mse": float(latent_mse[mask].mean()),
            "first_swing_rows": int(first.sum()),
            "first_swing_leg_rmse": float(squared["leg"][first].mean().sqrt())
            if first.any()
            else None,
        }

    all_rows = torch.ones_like(latent_mse, dtype=torch.bool)
    result = stats(all_rows)
    if per_case:
        result["by_source"] = {
            name: stats(data["source"] == i) for i, name in enumerate(("teacher", "student"))
        }
        result["by_snapshot"] = {
            serial: stats(data["snapshot_id"] == serial)
            for serial in data["snapshot_id"].unique().tolist()
        }
    return result


def gradient_probe(model, batch):
    params = tuple(model.encoder.parameters())
    _, terms = imitation_loss(model, batch, motion_only=True)
    gradients = {}
    losses = {
        "action": terms["action"],
        "weighted_latent": 0.1 * terms["latent"],
        "leg": terms["leg"],
    }
    for i, (key, value) in enumerate(losses.items()):
        grad = torch.autograd.grad(value, params, retain_graph=i + 1 < len(losses))
        gradients[key] = torch.cat([g.flatten() for g in grad])

    def cosine(a, b):
        return float(torch.nn.functional.cosine_similarity(gradients[a], gradients[b], dim=0))

    return {key + "_norm": float(value.norm()) for key, value in gradients.items()} | {
        "action_latent_cosine": cosine("action", "weighted_latent"),
        "leg_latent_cosine": cosine("leg", "weighted_latent"),
        "leg_action_cosine": cosine("leg", "action"),
    }


def plot_fit(history, path):
    fields = ("normalized_action_loss", "leg_rmse", "latent_mse")
    labels = ("Normalized action loss", "Leg target RMSE (rad)", "Latent MSE")
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    for axis, field, label in zip(axes, fields, labels, strict=True):
        for arm, stages in history.items():
            axis.plot(
                [x["update"] for x in stages],
                [x[field] for x in stages],
                label=f"{arm}, latent weight {WEIGHTS[arm]}",
            )
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel("Optimizer updates")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fit(args, initial, identity, recovery):
    raw, _, manifest = read_data(args.output)
    order = args.output / "sample_order.pt"
    if order.exists() or any((args.output / arm).exists() for arm in WEIGHTS):
        raise FileExistsError("Diagnostic training output already exists. Use a new run directory.")
    schedule = make_schedule(raw, args.seed)
    torch.save(schedule, order)
    order_hash = digest(order)
    data = {
        key: raw[key].to(args.device) for key in (*LABELS, "snapshot_id", "source", "first_swing")
    }
    schedule = schedule.to(args.device)
    curves, probes = {}, {}
    for arm, weight in WEIGHTS.items():
        folder = args.output / arm
        folder.mkdir()
        model = deepcopy(initial)
        optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=LR)
        frozen = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if not key.startswith("encoder.")
        }
        tracked = []
        probes[arm] = {}
        for step in range(STAGES[-1] + 1):
            if step % 100 == 0 or step in STAGES:
                model.eval()
                score = fit_metrics(model, data, per_case=step in STAGES)
                tracked.append(score | {"update": step})
                print(
                    f"{arm} {step} action={score['normalized_action_loss']:.6g} "
                    f"leg={score['leg_rmse']:.5f} latent={score['latent_mse']:.6g}",
                    flush=True,
                )
            if step in STAGES:
                assert all(
                    torch.equal(value, model.state_dict()[key]) for key, value in frozen.items()
                )
                save_student(
                    folder / f"step_{step:04d}.pt",
                    model,
                    identity,
                    iteration=step,
                    source_iteration=30499,
                    motion_only=True,
                    recovery=recovery,
                    training_stage="local_learning_diagnostic",
                    latent_weight=weight,
                    dataset_sha256=manifest["dataset_sha256"],
                    sample_order_sha256=order_hash,
                )
            if step in (0, STAGES[-1]):
                batch = {key: data[key][schedule[0]] for key in LABELS}
                probes[arm][step] = gradient_probe(model, batch)
            if step == STAGES[-1]:
                break
            model.train()
            batch = {key: data[key][schedule[step]] for key in LABELS}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = imitation_loss(model, batch, latent_weight=weight, motion_only=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        curves[arm] = tracked
        write_json(folder / "fit.json", {"curve": tracked, "gradients": probes[arm]})
    assert probes["A"][0] == probes["B"][0]
    assert (
        digest(args.output / "dataset.pt") == manifest["dataset_sha256"]
        and digest(order) == order_hash
    )
    write_json(
        args.output / "fit.json",
        {
            "curves": curves,
            "gradients": probes,
            "dataset_sha256": manifest["dataset_sha256"],
            "sample_order_sha256": order_hash,
            "seed": args.seed,
            "batch": BATCH,
            "updates": STAGES[-1],
            "lr": LR,
            "gradient_clip": 1.0,
            "snapshots": STAGES,
            "latent_weights": WEIGHTS,
        },
    )
    plot_fit(curves, args.output / "learning_curves.png")


def trace_probe(case, trace, fixed, model, bank):
    """Inspect the first sustained support mismatch and compare it to the frozen rows."""
    legs = list(ACTION_GROUPS["leg"])
    frame = trace["reference_frame"]
    plan = trace["planned_contact"]
    expected = support(plan.numpy())
    actual = support(trace["wheel_contact"].numpy())
    target_error = trace["executed_motion"][:, legs] - trace["teacher_motion"][:, legs]
    swing_rmse = ((target_error.square().reshape(-1, 4, 3).mean(-1) * (~plan)).sum(-1) / 2).sqrt()
    sustained = (
        (expected >= 0)
        & (expected != actual)
        & (swing_rmse.numpy() >= 0.075)
        & trace["valid"].numpy()
        & (frame.numpy() >= case["score_first"])
    )
    bad = (
        (np.convolve(sustained, np.ones(3, dtype=int), mode="valid") == 3).nonzero()[0]
        if len(frame) >= 3
        else []
    )
    window = (frame >= case["swing_first"]) & (frame <= case["swing_last"]) & trace["valid"]
    if not window.any() and not len(bad):
        return {}
    result = {}
    points = {}
    if window.any():
        points["first_swing_max_leg_error"] = int(
            torch.where(window, target_error.square().mean(-1), -1.0).argmax()
        )
    if len(bad):
        points["first_sustained_mismatch"] = int(bad[0])
    for name, at in points.items():
        motions = torch.stack((trace["teacher_motion"][at], trace["executed_motion"][at]))
        states = trace["robot_state"][at : at + 1].expand(2, -1)
        height = target_clearance(states, motions, bank)
        result[name] = {
            "step": at,
            "frame": int(frame[at]),
            "reference_contact": plan[at].tolist(),
            "actual_contact": trace["wheel_contact"][at].tolist(),
            "swing_leg_rmse_rad": float(swing_rmse[at]),
            "teacher_leg_rad": trace["teacher_motion"][at, legs].tolist(),
            "student_leg_rad": trace["executed_motion"][at, legs].tolist(),
            "target_wheel_clearance_mm_teacher_student": (1000 * height).tolist(),
        }
        rows = fixed["snapshot_id"] == case["id"]
        if rows.any():
            c = shared_condition_features(
                model.decoder,
                *(
                    trace[key][at : at + 1].to(model.decoder.action_center.device)
                    for key in LABELS[:3]
                ),
            )
            anchors = shared_condition_features(
                model.decoder, *(fixed[key][rows].to(c.device) for key in LABELS[:3])
            )
            distance = (anchors - c).square().mean(-1).sqrt()
            nearest = int(distance.argmin())
            result[name] |= {
                "nearest_fixed_condition_rms": float(distance[nearest]),
                "nearest_fixed_frame": int(fixed["reference_frame"][rows][nearest]),
                "nearest_fixed_source": int(fixed["source"][rows][nearest]),
            }
    return result


def common_window(results, traces, case):
    unique = []
    for trace in traces:
        frames, indices = np.unique(trace["reference_frame"].numpy(), return_index=True)
        valid = trace["valid"][indices].numpy()
        unique.append(
            {
                int(frame): int(idx)
                for frame, idx in zip(frames[valid], indices[valid], strict=True)
                if case["score_first"] <= frame <= case["turn_last"]
            }
        )
    common = sorted(set.intersection(*(set(rows) for rows in unique)))
    for result, trace, indices in zip(results, traces, unique, strict=True):
        result["common_reference_frames"] = len(common)
        if common:
            ids = [indices[frame] for frame in common]
            error = trace["robot_state"][ids, 12] - trace["command"][ids, 2]
            result["yaw_rate_rmse_common_frames"] = float(error.square().mean().sqrt())


@torch.inference_mode()
def same_state_probe(root, cases, fixed, decoder, bank, policies):
    """Compare actual policy targets at the restored pose and measure condition coverage."""
    output = {}
    for case in cases:
        serial = case["id"]
        rows = fixed["snapshot_id"] == serial
        device = decoder.action_center.device
        fields = LABELS[:3]
        condition = shared_condition_features(
            decoder, *(fixed[key][rows].to(device) for key in fields)
        )
        distance = torch.cdist(condition, condition) / condition.shape[-1] ** 0.5
        distance.fill_diagonal_(torch.inf)
        quantiles = condition.new_tensor([0.5, 0.95])
        region = {
            "fixed_leave_one_out_p50_p95": torch.quantile(distance.amin(1), quantiles).tolist(),
            "policies": {},
        }
        for name in policies:
            with np.load(root / "closed_loop" / f"{name}_{serial}.npz") as trace:
                state = torch.from_numpy(trace["robot_state"][:1])
                motion = torch.from_numpy(trace["executed_motion"][:1])
                if name == "teacher":
                    actual = state
                    region["initial_expected"] = {
                        "planned_contact": trace["planned_contact"][0].tolist(),
                        "command": trace["command"][0].tolist(),
                        "frame": int(trace["reference_frame"][0]),
                    }
                torch.testing.assert_close(state[:, :13], actual[:, :13], rtol=0, atol=1e-6)
                realized = shared_condition_features(
                    decoder, *(torch.from_numpy(trace[key][:25]).to(device) for key in fields)
                )
                nearest = (torch.cdist(realized, condition) / condition.shape[-1] ** 0.5).amin(1)
                region["policies"][name] = {
                    "same_initial_leg_targets_rad": motion[0, list(ACTION_GROUPS["leg"])].tolist(),
                    "same_initial_target_wheel_clearance_mm": (
                        1000 * target_clearance(actual, motion, bank)[0]
                    ).tolist(),
                    "first_25_steps_condition_distance_p50_p95": torch.quantile(
                        nearest, quantiles
                    ).tolist(),
                }
        output[serial] = region
    write_json(root / "same_state_action_probe.json", output)


def render_comparison(root, case, physical, scene, *, names=("A", "B"), filename="ab_rotation.mp4"):
    folder = root / "video"
    folder.mkdir()
    fps = 20
    views = []
    for arm in names:
        source = physical[arm][1]
        dst = folder / arm
        dst.mkdir()
        np.savez(
            dst / f"{case['episode']:04d}.npz",
            qpos=source["qpos"],
            reference_qpos=source["reference_qpos"],
        )
        shutil.copyfile(scene, dst / "scene.xml")
        views.append(render(dst, case["episode"], fps=fps)["video"])
    output = root / filename
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    layers = []
    for i, arm in enumerate(names):
        summary = physical[arm][0]
        caption = (
            f"{arm} | {summary['alternations']} alternations | end {summary['steps'] / 50:.2f} s"
        )
        layers.append(
            f"[{i}:v]crop=800:540:800:0,drawbox=x=0:y=0:w=800:h=40:color=white:t=fill,"
            f"drawtext=fontfile={font}:text={caption}:x=12:y=8:fontsize=20:fontcolor=black[v{i}]"
        )
    layers.append("[v0][v1]hstack=inputs=2:shortest=0[out]")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            views[0],
            "-i",
            views[1],
            "-filter_complex",
            ";".join(layers),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    write_json(
        root / "video.json",
        {
            "snapshot_id": case["id"],
            "episode": case["episode"],
            "arms": {arm: physical[arm][0] for arm in names},
        },
    )


@torch.inference_mode()
def evaluate(args, original, catalogue, teacher, historical, identity, recovery, bank):
    fixed, states, manifest = read_data(args.output)
    final = deepcopy(historical)
    warm_start_student(final, args.final.with_name("student.pt"), identity)
    final_state = load(args.final)["student"]
    for group, tensors in final.learned_state().items():
        for key, value in tensors.items():
            torch.testing.assert_close(value.cpu(), final_state[group][key], rtol=0, atol=0)
    cases = states["difficult"] + states["controls"]
    hard = len(states["difficult"])
    root = args.output / "closed_loop"
    root.mkdir()
    outcomes, traces = {}, {}
    main_policies = ("teacher", "historical", "final", "A_3000", "B_3000")
    order_hash = digest(args.output / "sample_order.pt")
    # Step 0 shares the identical historical policy. Evaluate the three trained checkpoints of each arm.
    policies = [("teacher", None), ("historical", historical), ("final", final)]
    for arm in WEIGHTS:
        for step in STAGES[1:]:
            policies.append((f"{arm}_{step:04d}", args.output / arm / f"step_{step:04d}.pt"))
    extra_fit = fit_metrics(
        final,
        {
            key: fixed[key].to(args.device)
            for key in (*LABELS, "snapshot_id", "source", "first_swing")
        },
        per_case=True,
    )
    for name, policy in policies:
        student = policy
        if isinstance(policy, Path):
            checkpoint = load(policy)
            assert checkpoint["dataset_sha256"] == manifest["dataset_sha256"]
            assert checkpoint["sample_order_sha256"] == order_hash
            student = deepcopy(historical)
            warm_start_student(student, policy, identity)
            student.eval()
        scene = root / f"{name}.xml"
        result, _ = rollout(
            args,
            original,
            catalogue,
            cases,
            states["reference_plan"],
            teacher,
            student,
            recovery,
            scene,
            detail=True,
        )
        outcomes[name], traces[name] = {}, {}
        for i, (case, (stats, trace)) in enumerate(zip(cases, result, strict=True)):
            if student is not None and i < hard:
                stats["action_probes"] = trace_probe(case, trace, fixed, student, bank)
            id_ = str(case["id"])
            outcomes[name][id_] = stats
            trace_path = root / f"{name}_{id_}.npz"
            np.savez_compressed(trace_path, **{key: value.numpy() for key, value in trace.items()})
            if name in main_policies:
                traces[name][id_] = {
                    key: trace[key]
                    for key in (
                        "reference_frame",
                        "valid",
                        "robot_state",
                        "command",
                        "qpos",
                        "reference_qpos",
                    )
                }
        write_json(root / f"{name}.json", outcomes[name])
        print(
            f"{name}: difficult {sum(outcomes[name][str(c['id'])]['completed'] for c in cases[:hard])}/{hard}; "
            f"controls {sum(outcomes[name][str(c['id'])]['completed'] for c in cases[hard:])}/2",
            flush=True,
        )

    for case in cases:
        i = str(case["id"])
        common_window(
            [outcomes[name][i] for name in main_policies],
            [traces[name][i] for name in main_policies],
            case,
        )
    write_json(
        args.output / "closed_loop.json",
        {
            "cases": [str(case["id"]) for case in cases[:hard]],
            "controls": [str(case["id"]) for case in cases[hard:]],
            "policies": outcomes,
            "final_fixed_fit": extra_fit,
            "iteration_zero": "historical",
        },
    )
    same_state_probe(args.output, cases[:hard], fixed, teacher.decoder, bank, main_policies)

    def score(case):
        k = str(case["id"])
        a, b = (outcomes[name][k] for name in ("A_3000", "B_3000"))
        return (
            a["completed"] != b["completed"],
            abs(a["alternations"] - b["alternations"]),
            max(a["alternations"], b["alternations"]),
        )

    chosen = max(cases[:hard], key=score)
    k = str(chosen["id"])
    render_comparison(
        args.output,
        chosen,
        {arm: (outcomes[f"{arm}_3000"][k], traces[f"{arm}_3000"][k]) for arm in WEIGHTS},
        root / "A_3000.xml",
    )
