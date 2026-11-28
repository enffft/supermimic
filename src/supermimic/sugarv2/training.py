"""Scene-disjoint behavior cloning on synthesized reference states."""

import json
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.sugarv2.references import pilot_index
from supermimic.sugarv2.student import Student, file_sha256, privileged_features
from supermimic.sugarv2.wbc import command_window, commands_from_reference, load_wbc


def split_scenes(rows, seed):
    strata = defaultdict(list)
    for row in rows:
        strata[row["ball_count"]].append(row)
    rng = np.random.default_rng(seed)
    split = {}
    for group in strata.values():
        order = rng.permutation(len(group))
        if len(order) < 3:
            raise ValueError("Need at least three distinct scenes per ball-count stratum")
        for i, index in enumerate(order):
            split[group[index]["episode_id"]] = ("validation" if i == 0 else "test" if i == 1 else "train")
    return split


def features_from_reference(clip, frames, basket):
    ball_id = clip["active_ball_id"][frames]
    as_float = lambda x: torch.as_tensor(x, dtype=torch.float32)
    return privileged_features(
        *(as_float(clip[key][frames]) for key in
          ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "arm_q", "arm_qd")),
        as_float(clip["ee_pose_actual_world"][frames, :3]),
        as_float(clip["ball_reference_positions"][frames, ball_id]),
        as_float(np.broadcast_to(basket, (len(frames), 3)).copy()),
        torch.from_numpy(clip["object_attached_reference"][frames, ball_id]),
    )


@torch.no_grad()
def collect(args, policy, split):
    parts = defaultdict(list)
    encoder = policy.encoders[policy.cfg.goal_interface]
    for row in pilot_index(args.dataset):
        episode_id = row["episode_id"]
        source = args.dataset / row["npz_path"]
        with np.load(source, allow_pickle=False) as clip:
            frames = np.arange(0, len(clip["time"]), args.stride)
            frames = frames[clip["active_ball_id"][frames] >= 0]
            basket = json.loads((args.dataset / row["scene_path"]).read_text())["basket_pose"][:3]
            obs = features_from_reference(clip, frames, basket)
            goal = command_window(commands_from_reference(clip), torch.from_numpy(frames))
            z = torch.cat([encoder(batch.to(args.device)).cpu() for batch in goal.split(512)])
            jaws = torch.as_tensor(clip["gripper_q"][frames].mean(axis=1) / .05, dtype=torch.float32)
            interaction = torch.from_numpy(np.isin(clip["task_phase"][frames],
                                           ["PREPARE", "PRE_GRASP", "DESCEND", "GRASP", "LIFT", "PLACE", "RELEASE"]))
            parts[split[episode_id]].append((obs, z, jaws, interaction))
    return {key: tuple(torch.cat(field) for field in zip(*value)) for key, value in parts.items()}


def metrics(model, data, device, baseline):
    x, z, jaw, interaction = data
    with torch.no_grad():
        predicted = [model(batch.to(device)) for batch in x.split(1024)]
        z_pred, jaw_pred = (torch.cat([item[i].cpu() for item in predicted]) for i in range(2))
        z_mae = (z - z_pred).abs().mean(dim=-1)
        jaw_mae = (jaw - jaw_pred).abs() * .05
        return {
            "frames": x.shape[0],
            "latent_mae": float(z_mae.mean()),
            "latent_mean_baseline_mae": float((z - baseline[0]).abs().mean()),
            "interaction_latent_mae": float(z_mae[interaction].mean()),
            "jaw_mae_mm": float(jaw_mae.mean() * 1000.),
            "interaction_jaw_mae_mm": float(jaw_mae[interaction].mean() * 1000.),
            "jaw_mean_baseline_mae_mm": float((jaw - baseline[1]).abs().mean() * 50.),
        }


def train(args):
    torch.manual_seed(args.seed)
    policy, checkpoint = load_wbc(args.controller, args.device)
    split = checkpoint["split"]
    data = collect(args, policy, split)
    x, z, jaw, interaction = data["train"]
    architecture = dict(input_size=x.shape[1], latent_size=z.shape[1], width=192)
    model = Student(**architecture).to(args.device)
    model.mean.copy_(x.mean(dim=0))
    model.scale.copy_(x.std(dim=0).clamp_min(.025))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best = float("inf")
    history = []
    baseline = (z.mean(dim=0), jaw.mean())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(x)).split(512):
            latent, gripper = model(x[idx].to(args.device))
            loss_z = (latent - z[idx].to(args.device)).square().mean(dim=-1)
            loss_jaw = F.smooth_l1_loss(gripper, jaw[idx].to(args.device), reduction="none", beta=.10)
            weight = 1. + 2. * interaction[idx].to(args.device)
            loss = ((loss_z + loss_jaw) * weight).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = metrics(model, data["validation"], args.device, baseline)
        history.append(val)
        score = val["interaction_latent_mae"] + val["interaction_jaw_mae_mm"] / 50.
        if score < best:
            best, best_state = score, deepcopy(model.state_dict())
            best_epoch = epoch + 1
        print(f"epoch {epoch + 1:2d} val latent MAE {val['latent_mae']:.4f} jaw {val['jaw_mae_mm']:.2f} mm", flush=True)
    model.load_state_dict(best_state)
    result = {"seed": args.seed, "stride": args.stride, "best_epoch": best_epoch, "split": split,
              "label_source": "new WBC encoder on explicit commands from aligned kinematic references",
              "controller": str(args.controller.resolve()),
              "controller_sha256": file_sha256(args.controller),
              "dataset_index_sha256": file_sha256(args.dataset / "dataset_index.jsonl"),
              "validation_history": history,
              "metrics": {key: metrics(model, value, args.device, baseline) for key, value in data.items()}}
    torch.save({"student": model.cpu().state_dict(), "architecture": architecture,
                "controller_sha256": result["controller_sha256"], "split": split},
               args.output_dir / "student.pt")
    (args.output_dir / "offline_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))
