#!/usr/bin/env python3
"""Evaluate the staged M1 transfer after the timed RL run has finished."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from m1_cvae_transfer import FIELDS, collection, representation
from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.tracking_checkpoint import TrackingCheckpoints
from supermimic.sugarv2.tracking_model_train import development_rank, evaluate, evaluation_actor


def read(path):
    return json.loads(path.read_text())


def evaluate_policy(args, catalog, checkpoint, output, *, prior=False):
    result = output / "results.json"
    if not result.exists():
        evaluate(SimpleNamespace(controller=args.controller, clean=catalog, checkpoint=checkpoint,
                                 output=output, cpus=args.cpus, device=args.device, seed=args.seed,
                                 per_count=5, split="validation", batch=10, steps=11100,
                                 prior_policy=prior, cvae_diagnostics=True, traces=False))
    return read(result)


def summarize(result):
    rows = result["scenes"]
    tracking = {key: float(np.mean([row["tracking"][key] for row in rows]))
                for key in ("base_xy_m", "base_yaw_rad", "tcp_m", "leg_rad", "arm_rad")}
    per_target = {}
    for index in range(4):
        eligible = [row for row in rows if row["ball_count"] > index]
        per_target[str(index + 1)] = dict(
            scenes=len(eligible),
            **{key: sum(any(m["task"] == index and m[key] for m in row["per_target"]) for row in eligible)
               for key in ("assisted_capture", "lift", "placed")},
        )
    turns = [row["turn_gait"] for row in rows if row["turn_gait"]["frames"]]
    gait = {key: float(np.mean([r[key] for r in turns if r[key] is not None]))
            for key in ("diagonal_fraction", "four_wheel_fraction", "lateral_slip_rms_m_s")
            if any(r[key] is not None for r in turns)}
    return dict(count=len(rows), **{key: sum(row[key] for row in rows)
                   for key in ("success", "placements", "falls", "drops")}, tracking=tracking,
                per_target=per_target, turn_gait=gait,
                mean_duration_s=float(np.mean([sum(row["phase_steps"].values()) / 50 for row in rows])),
                same_state_latent_mse=float(np.mean([row["cvae_same_state"]["latent_mse"] for row in rows])))


@torch.no_grad()
def near_neighbors(actor, inputs, layout, generator):
    sample = torch.randperm(len(layout), generator=generator)[:4096]
    x = shared_condition_features(actor.decoder, *(v[sample] for v in inputs[:3]))
    z = actor.encode_posterior(*(v[sample] for v in inputs), sample=False)[2]
    action = actor.decoder.motion(actor.decoder.logits(*(v[sample] for v in inputs[:3]), z))
    result, neighbor = [], []
    labels = layout[sample].to(x.device)
    for start in range(0, len(x), 256):
        selected = slice(start, start + 256)
        distance = torch.cdist(x[selected], x) / x.shape[-1]**.5
        distance.masked_fill_(labels[selected, None] == labels[None], torch.inf)
        dist, match = distance.min(-1)
        result.append(dist)
        neighbor.append(match)
    radius, j = torch.cat(result), torch.cat(neighbor)
    good = torch.isfinite(radius)
    if not good.any():
        return None
    cutoff = radius[good].quantile(.25)
    good &= radius <= cutoff
    return dict(rows=int(good.sum()), distance_p25=float(cutoff),
                latent_rms=float((z[good] - z[j[good]]).square().mean().sqrt()),
                action_rms={k: float((action[good][:, v] - action[j[good]][:, v]).square().mean().sqrt())
                            for k, v in ACTION_GROUPS.items() if k != "jaw"})


def fixed_representation(args, catalog, checkpoints, root):
    path = root / "fixed_physical"
    if not (path / "manifest.json").exists():
        collection(SimpleNamespace(controller=args.controller, clean=catalog, checkpoint=args.source, output=path,
                                    cpus=args.cpus, device=args.device, seed=args.seed, split="validation",
                                    per_count=5, envs=10, steps=11100, stride=5))
    manifest = read(path / "manifest.json")
    data = []
    for shard in manifest["shards"]:
        disk = path / shard["file"]
        if digest(disk) != shard["sha256"]:
            raise ValueError(f"Held-out data changed: {disk}")
        data.append(torch.load(disk, weights_only=True, mmap=True))
    combined = {key: torch.cat([item[key] for item in data]) for key in (*FIELDS, "target", "phase", "layout")}
    second = ((combined["target"] == 1) & (combined["phase"] <= 2)).nonzero(as_tuple=True)[0]
    original = assets(args.controller)
    example = balanced_layouts(catalog, "validation", 1, args.seed)[0]
    result = {}
    for name, checkpoint in checkpoints.items():
        actor = evaluation_actor(SimpleNamespace(controller=args.controller, checkpoint=checkpoint,
                                 device=args.device, cpus=args.cpus), original, example, root)
        rng = torch.Generator().manual_seed(args.seed)
        result[name] = {}
        for group, matched in (("all", torch.arange(len(combined["target"]))), ("second_approach_to_grasp", second)):
            if not len(matched):
                continue
            selected = matched[torch.randperm(len(matched), generator=rng)[:16384]]
            values = [combined[k][selected].to(args.device) for k in FIELDS]
            metrics = representation(actor, values)
            metrics["samples"] = len(selected)
            if group != "all":
                metrics["nearest_cross_layout"] = near_neighbors(actor, values, combined["layout"][selected], rng)
            result[name][group] = metrics
    return result


def videos(args, checkpoints, case, root):
    from render_m1_tracking_comparison import render

    original = assets(args.controller)
    for name, prior in (("source", False), ("best", False), ("best", True)):
        path = root / f"video_{name}_{'prior' if prior else 'posterior'}"
        path.mkdir(exist_ok=True)
        if (path / "reference_vs_physical.mp4").exists():
            continue
        actor = evaluation_actor(SimpleNamespace(controller=args.controller, checkpoint=checkpoints[name],
                                 device=args.device, cpus=args.cpus), original, case, path)
        physical_evaluate(original, actor, None, [case], args.cpus, path, 11100, video=True,
                          reference_gripper=True, prior_policy=prior)
        render(path, case["episode_id"], fps=16)


def curves(run, rl, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    repair = [json.loads(line) for line in (run / "repair/steps.jsonl").open()]
    fields = ("motion", "kl", "process_return", "gradient_norm", "posterior_latent_variance")
    updates = []
    with (rl / "training.jsonl").open() as stream:
        for index, line in enumerate(stream):
            if index % 20:
                continue
            row = json.loads(line)
            for actor in row["actor"]:
                updates.append((row["elapsed_s"]/60, [actor["cvae"].get(key, actor.get(key)) for key in fields]))
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    for i, key in enumerate(fields):
        ax = axes.flat[i]
        if updates:
            ax.plot([x for x, _ in updates], [y[i] for _, y in updates], linewidth=.7, label="RL")
        if key in ("motion", "kl"):
            ax.plot([x["elapsed_s"]/60 for x in repair], [x[key] for x in repair], linewidth=.7, label="Repair")
            ax.set_yscale("log")
        ax.set(title=key, xlabel="Stage minutes")
        ax.legend()
    axes.flat[-1].axis("off")
    fig.savefig(root / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "source", "old-clean", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rl", type=Path)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", nargs="+", type=int, default=list(range(0,20,2)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    catalog = args.run / "catalog"
    rl = args.rl or args.run / "rl"
    root = args.run / "evaluation"
    root.mkdir(exist_ok=True)
    training = read(rl / "summary.json")
    if not (rl / "final/state.pt").is_file() or training["counts"]["actor_updates"] < 1:
        raise ValueError("No completed RL run with Actor updates")
    candidates = sorted(set((rl / "checkpoints").glob("block_*")) | set((args.run / "rl/checkpoints").glob("block_*")))
    scored = []
    for candidate in candidates:
        result = evaluate_policy(args, catalog, candidate, root / f"new_{candidate.name}")
        ranked = development_rank(result["scenes"], "task")
        scored.append((ranked, candidate))
    _, best = max(scored, key=lambda pair: pair[0])
    TrackingCheckpoints.alias(rl, "best", Path(os.path.relpath(best, rl)))
    checkpoints = dict(source=args.source, repaired=args.run/"repair/teacher.pt", best=best, final=rl/"final")
    summaries = {}
    for set_name, clean in (("old", args.old_clean), ("new", catalog)):
        summaries[set_name] = {}
        for name, checkpoint in checkpoints.items():
            folder = root / (f"new_{checkpoint.resolve().name}" if set_name == "new" and name in ("best", "final")
                             else f"{set_name}_{name}")
            result = evaluate_policy(args, clean, checkpoint, folder)
            summaries[set_name][name] = summarize(result)
        for name in ("best", "final"):
            result = evaluate_policy(args, clean, checkpoints[name], root / f"{set_name}_{name}_prior", prior=True)
            summaries[set_name][name+"_prior"] = summarize(result)
    fixed = fixed_representation(args, catalog, checkpoints, root)
    write_json(root / "summary.json", dict(checkpoints={k:str(v.resolve()) for k,v in checkpoints.items()},
               training=training, candidates={p.name:list(score) for score,p in scored},
               closed_loop=summaries, representation=fixed))
    curves(args.run, rl, root)
    repair = read(args.run / "repair/summary.json")
    migration = read(rl / "migration.json")
    summary = root / "m1_cvae_teacher_transfer_training.md"
    report = ["# M1 CVAE Teacher 表征适配与续训", "",
              f"运行目录为 `{args.run.resolve()}`。正式训练耗时 {training['elapsed_s']/60:.1f} 分钟，"
              f"完成 {training['counts']['actor_updates']} 次 Actor 更新。", "",
              f"正式计时前的 World Model 预热和 Critic 校准共用时 {training['wm_warmup_s']/60:.1f} 分钟。", "",
              f"修复使用 {repair['physical_samples']:,} 个真实样本，{repair['seconds']/60:.1f} 分钟，"
              f"完成 {repair['updates']:,} 次更新。冻结模块逐张量相等，同输入确定性动作逐元素相等。", "",
              f"源 Teacher SHA-256 为 `{migration['source_teacher_sha256']}`。迁移只读取权重，"
              "物理环境、Replay、Critic、优化器和训练计数在新库重新建立。", "",
              f"完整恢复点为 `{(rl/'final/state.pt').resolve()}`。最佳恢复点为 `{best/'state.pt'}`。", "",
              "| 验证集 | 策略 | 完整成功 | 投放 | 跌倒 | 掉球 | XY RMSE (mm) | TCP RMSE (mm) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, rows in summaries.items():
        for name, item in rows.items():
            report.append(f"| {label} | {name} | {item['success']}/{item['count']} | {item['placements']} | "
                          f"{item['falls']} | {item['drops']} | {1000*item['tracking']['base_xy_m']:.2f} | "
                          f"{1000*item['tracking']['tcp_m']:.2f} |")
    report.extend(["", "| 权重 | Posterior MSE | Prior MSE | KL/维 | 确定性 latent MSE |",
                   "| --- | ---: | ---: | ---: | ---: |"])
    for name, groups in fixed.items():
        item = groups["all"]
        report.append(f"| {name} | {item['posterior_reconstruction']:.6g} | {item['prior_reconstruction']:.6g} | "
                      f"{item['kl_per_dim']:.6g} | {item['latent_mse']:.6g} |")
    prior = summaries["new"]["best_prior"]
    source_old, best_old = (summaries["old"][name] for name in ("source", "best"))
    source_new, best_new = (summaries["new"][name] for name in ("source", "best"))
    before, after = (fixed[name]["all"] for name in ("source", "best"))
    ready = (best_old["success"] >= source_old["success"] - 2 and best_new["success"] >= source_new["success"]
             and best_new["placements"] >= source_new["placements"]
             and after["posterior_reconstruction"] < before["posterior_reconstruction"]
             and after["kl_per_dim"] < before["kl_per_dim"])
    report.extend(["", f"Best Prior 在新布局完成 {prior['success']}/{prior['count']} 场。该评测沿用参考夹爪及当前仿真任务接口。",
                   "专家 Teacher 检查要求旧验证完整成功最多下降 2 场、新验证成功和投放至少达到零样本水平，"
                   "且 Posterior 重建与 KL 均改善。" + ("本次通过该检查。" if ready else "本次结果尚未达到该标准。"),
                   "", "[逐球、步态、近邻和表征明细](summary.json) · [训练曲线](training_curves.png)",
                   "", "实际训练命令保存于运行目录的 `train.command.sh`，迁移记录保存于 `rl/migration.json`。"])
    summary.write_text("\n".join(report)+"\n")
    best_result = read(root / f"new_{best.name}" / "results.json")
    case = max(best_result["scenes"], key=lambda r: (r["success"], r["placements"], r["ball_count"]))
    videos(args, checkpoints, case, root)


if __name__ == "__main__":
    main()
