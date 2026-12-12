"""Evaluate Stage 0 milestones on matched fixed, random and changing commands."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.unilab.evaluate import VELOCITIES, run_case
from supermimic.push_elevator.unilab.train import write_json

SEED = 731


@torch.inference_mode()
def evaluate_case(payload, commands, dt_seconds):
    worlds = commands.shape[1]
    env = ppo.build_env(
        payload["run_config"], backend="mujoco", num_envs=worlds, command=(0.0, 0.0, 0.0)
    )
    try:
        vector = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, payload["run_config"], payload)
        task = env.task
        live = torch.ones(worlds, dtype=torch.bool)
        failed = torch.zeros_like(live)
        counts = torch.zeros(worlds)
        total = torch.zeros(worlds, 12)
        peak_delta = torch.zeros(worlds)
        contact_starts = torch.zeros(worlds, 4)
        previous_contact = torch.zeros(worlds, 4, dtype=torch.bool)
        pos0 = task.pose_state()[:, :3].clone()
        max_displacement = torch.zeros(worlds)
        for step in range(round(dt_seconds / task.dt)):
            command = commands[min(step, len(commands) - 1)]
            task.command.copy_(command)
            obs = vector.get_observations()
            obs["task"][:, :3] = command
            action = actor(obs)
            delta = (task.targets.decode(action) - task.previous_target).abs()
            _, _, done, _ = vector.step(action)
            metrics = task.last_stats
            error = (
                torch.stack((metrics["body_vx"], metrics["body_vy"], metrics["body_yaw_rate"]), -1)
                - command
            )
            contacts = task.contact_force[:, 0, :, 2] > 0.1
            # At autoreset the new row has empty contact buffers. Exclude it
            # from gait fractions, while scoring the last pre-reset velocities.
            gait = live & ~done
            diagonal_only = (contacts.sum(-1) == 2) & (
                (contacts[:, 0] & contacts[:, 3]) | (contacts[:, 1] & contacts[:, 2])
            )
            total[:, :5] += (
                torch.cat(
                    (error.square(), metrics["slip"][:, None], metrics["saturation"][:, None]), -1
                )
                * live[:, None]
            )
            total[:, 5] += delta.mean(-1) * live
            total[:, 6:10] += contacts * gait[:, None]
            total[:, 10] += diagonal_only * gait
            total[:, 11] += gait
            peak_delta = torch.maximum(peak_delta, delta.amax(-1) * live)
            contact_starts += (~previous_contact & contacts) * gait[:, None]
            previous_contact = contacts
            max_displacement = torch.maximum(
                max_displacement, (task.pose_state()[:, :2] - pos0[:, :2]).norm(dim=-1) * gait
            )
            counts += live
            failed |= metrics["fall"] & live
            live &= ~done
            if not live.any():
                break
        per_world = total[:, :6] / counts[:, None].clamp_min(1)
        avg = per_world.mean(0)
        return {
            "worlds": worlds,
            "falls": int(failed.sum()),
            "mean_scored_steps": float(counts.mean()),
            "xy_rmse": float(avg[:2].sum().sqrt()),
            "yaw_rmse": float(avg[2].sqrt()),
            "axis_rmse": avg[:3].sqrt().tolist(),
            "slip_mps": float(avg[3]),
            "saturation": float(avg[4]),
            "mean_target_delta_rad": float(avg[5]),
            "max_target_delta_rad": float(peak_delta.max()),
            "duty_factor": (total[:, 6:10].sum(0) / total[:, 11].sum().clamp_min(1)).tolist(),
            "diagonal_only_fraction": float(total[:, 10].sum() / total[:, 11].sum().clamp_min(1)),
            "foot_contacts_per_second": (
                contact_starts.sum(0) / (total[:, 11].sum() * task.dt).clamp_min(1e-6)
            ).tolist(),
            "mean_max_horizontal_drift_m": float(max_displacement.mean()),
        }
    finally:
        env.close()


def evaluate(path):
    payload = ppo.read_checkpoint(path)
    fixed = {
        name: evaluate_case(payload, torch.tensor(command).view(1, 1, 3).expand(1, 8, 3), 5)
        for name, command in VELOCITIES.items()
    }
    # Held-out draws. All checkpoints see the same commands on the same rows.
    from supermimic.push_elevator.unilab.curriculum import VelocitySampler

    sampler = VelocitySampler(ppo.read_settings()["loco"], "cpu")
    rng = torch.Generator().manual_seed(SEED)
    random, _, _ = sampler.sample(32, rng)
    transitions, _, _ = sampler.sample(7 * 24, rng)
    knots = torch.cat((torch.zeros(1, 24, 3), transitions.reshape(7, 24, 3), torch.zeros(1, 24, 3)))
    time = torch.arange(500) / 62.5
    left = time.long()
    continuous = torch.lerp(knots[left], knots[left + 1], (time - left)[:, None, None])
    return {
        "checkpoint": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "update": payload["update"],
        "training_seconds": payload["elapsed"],
        "fixed": fixed,
        "random": evaluate_case(payload, random[None], 5),
        "variable": evaluate_case(payload, continuous, 10),
        "random_commands": random.tolist(),
        "variable_knots": knots.tolist(),
    }


def score(row):
    fixed = list(row["fixed"].values())
    xy = sum(r["xy_rmse"] for r in fixed) / len(fixed)
    yaw = sum(r["yaw_rmse"] for r in fixed) / len(fixed)
    suites = [*fixed, row["random"], row["variable"]]
    penalty = (
        sum(
            a + 0.5 * b
            for a, b in (
                (xy, yaw),
                (row["random"]["xy_rmse"], row["random"]["yaw_rmse"]),
                (row["variable"]["xy_rmse"], row["variable"]["yaw_rmse"]),
            )
        )
        / 3
    )
    return sum(r["falls"] for r in suites), penalty, sum(r["slip_mps"] for r in suites)


def verify_transfer(path, copy_loco_head):
    payload = ppo.read_checkpoint(path)
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    env = ppo.build_env(cfg, backend="mujoco", num_envs=4, reset=0)
    try:
        vec = ppo.DualHeadVector(env)
        runner = OnPolicyRunner(vec, ppo.runner_config(vec, cfg), device="cpu")
        origin = ppo.initialize_from_model(path, runner, copy_loco_head=copy_loco_head)
        alg = runner.alg
        actor = alg.actor
        src = payload["rsl"]["actor_state_dict"]
        for name, param in actor.state_dict().items():
            if name.startswith(("mlp.", "loco_head.", "log_std_loco", "obs_normalizer.")):
                torch.testing.assert_close(param, src[name], rtol=0, atol=0)
        for param in (*actor.mlp.parameters(), *actor.loco_head.parameters(), actor.log_std_loco):
            assert not param.requires_grad
        assert not alg.optimizer.state
        weight = actor.mani_head[0].weight
        assert not weight[:, 512:].any()
        torch.testing.assert_close(
            weight[:, :512],
            src["loco_head.0.weight" if copy_loco_head else "mani_head.0.weight"],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(actor.log_std_mani, src["log_std_mani"], rtol=0, atol=0)
        return origin
    finally:
        env.close()


def videos(path, out):
    payload = ppo.read_checkpoint(path)
    for name in ("standing", "forward_05", "backward", "left", "yaw_right", "mixed"):
        cfg = payload["run_config"]
        env = ppo.build_env(
            cfg, backend="mujoco", num_envs=1, command=VELOCITIES[name], visual=True
        )
        try:
            actor = ppo.load_policy(env, cfg, payload)
            run_case(actor, ppo.DualHeadVector(env), 5, video=out / f"best_{name}.mp4")
        finally:
            env.close()


def plot(run, out, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    minutes = [item["elapsed_seconds"] / 60 for item in log]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, fields, title in zip(
        axes.flat,
        (
            ("loco/velocity_rmse", "loco/yaw_rmse"),
            ("ppo/loco_kl", "ppo/loco_clip_fraction"),
            (
                "loco/direction/backward/xy_rmse",
                "loco/direction/yaw_right/yaw_rmse",
                "loco/direction/yaw_left/yaw_rmse",
            ),
            ("loco/fall_rate", "ppo/action_saturation"),
        ),
        (
            "Rollout tracking RMSE",
            "PPO KL and clip fraction",
            "Backward and turning RMSE",
            "Falls and action saturation",
        ),
        strict=True,
    ):
        for key in fields:
            window = []
            smooth = []
            for row in log:
                window.append(row[key])
                smooth.append(sum(window[-10:]) / len(window[-10:]))
            ax.plot(minutes, smooth, label=key.rsplit("/", 2)[-2] + "/" + key.split("/")[-1])
        ax.set(title=title, xlabel="PPO minutes")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("xy_rmse", "yaw_rmse"), strict=True):
        labels = list(data)
        for suite in ("fixed", "random", "variable"):
            values = [
                sum(x[key] for x in r[suite].values()) / len(r[suite])
                if suite == "fixed"
                else r[suite][key]
                for r in data.values()
            ]
            ax.plot(labels, values, marker="o", label=suite)
        ax.set_title(key)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "milestones.png", dpi=160)
    plt.close(fig)


def write_report(report, data, best_label, run, out, migration):
    best = data[best_label]
    artifact_link = Path(os.path.relpath(out, report.resolve().parent))
    lines = [
        "## 正式训练与评估结果",
        "",
        f"正式训练已完成，累计 {data['120min']['training_seconds'] / 60:.2f} 分钟（120 分钟节点权重），"
        f"最新 checkpoint 更新 {ppo.read_checkpoint(run / 'checkpoint.pt')['update']}。",
        f"选中 **{best_label}**（Update {best['update']}）。筛选优先级为全部评估跌倒数、"
        "固定/随机/连续三套等权的 XY RMSE + 0.5×Yaw RMSE，最后比较滑移。",
        "如果所有新节点均落后，则保留历史 900。",
        "",
        "| 权重 | 固定 XY/Yaw RMSE | 随机 XY/Yaw RMSE | 变速 XY/Yaw RMSE | 三套合计跌倒 / 136 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, row in data.items():
        fixed = list(row["fixed"].values())
        xy = sum(x["xy_rmse"] for x in fixed) / len(fixed)
        yaw = sum(x["yaw_rmse"] for x in fixed) / len(fixed)
        rnd, seq = row["random"], row["variable"]
        lines.append(
            f"| {label} | {xy:.3f}/{yaw:.3f} | {rnd['xy_rmse']:.3f}/{rnd['yaw_rmse']:.3f} | "
            f"{seq['xy_rmse']:.3f}/{seq['yaw_rmse']:.3f} | {score(row)[0]} |"
        )
    lines.extend(
        [
            "",
            "| 最佳权重固定指令 | XY/Yaw RMSE | 平均滑移 m/s | 平均目标步差 rad | 饱和率 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, row in best["fixed"].items():
        lines.append(
            f"| {name} | {row['xy_rmse']:.3f}/{row['yaw_rmse']:.3f} | {row['slip_mps']:.3f} | "
            f"{row['mean_target_delta_rad']:.3f} | {row['saturation']:.2%} |"
        )
    drift = best["fixed"]["standing"]["mean_max_horizontal_drift_m"]
    lines.extend(
        [
            "",
            f"最佳权重在零速度命令的 5 秒回合中，平均最大水平偏移 {drift:.3f} m。",
            "步态以四足接触占空比、每足着地频率和对角支撑比例量化，并附视频供观察。",
            "评估足端滑移使用着地足球球心水平速度，采样频率为 50 Hz。",
            "",
            f"[训练曲线]({artifact_link / 'training.png'}) · [节点对比]({artifact_link / 'milestones.png'}) · "
            f"[逐方向、滑移、步态和站立数据]({artifact_link / 'evaluation.json'})",
            "",
            f"最佳权重位于 `{best['checkpoint']}`。",
            *(
                [
                    f"已验证两种 Mani 初始化。复制 Loco Head 后，同一 latent 下 Mani 与 Loco 动作输出最大差 "
                    f"`{migration['copy']['initial_same_latent_mani_max_abs_delta']:.3g}`。"
                    "兼容旧 Mani Head 的初始化也通过，两个分支均重建空优化器。"
                ]
                if migration
                else ["历史 900 仍为最优。验证的复制方案以最佳新 Stage 0 节点为源，详见迁移记录。"]
            ),
            "",
            f"[迁移验证]({artifact_link / 'migration.json'}) · [代表性视频目录]({artifact_link})",
            "",
        ]
    )
    start = "<!-- stage0-results-start -->"
    end = "<!-- stage0-results-end -->"
    old = report.read_text()
    first, tail = old.split(start, 1)
    _, last = tail.split(end, 1)
    report.write_text(first + start + "\n\n" + "\n".join(lines) + "\n" + end + last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    out = (args.run / "review").resolve()
    out.mkdir(exist_ok=True)
    status = json.loads((args.run / "status.json").read_text())
    if status["state"] != "finished" or status["elapsed_seconds"] < 7200:
        raise RuntimeError(f"Stage 0 training is incomplete: {status}")
    paths = {"source900": args.source}
    paths.update(
        {
            f"{minute}min": args.run / f"checkpoint_{minute:03d}min.pt"
            for minute in (0, 30, 60, 90, 120)
        }
    )
    # Timed milestones retain the closest state. Include the terminal state if it differs.
    if not paths["120min"].samefile(args.run / "checkpoint.pt"):
        paths["final"] = args.run / "checkpoint.pt"
    data = {}
    for label, path in paths.items():
        data[label] = evaluate(path)
        write_json(out / "partial.json", data)
        print(f"Evaluated {label}", flush=True)
    best_label = min(data, key=lambda label: score(data[label]))
    new_label = min((k for k in data if k != "source900"), key=lambda label: score(data[label]))
    # A Stage 0 checkpoint with actor-equivalent Update 900 is eligible for copying the Loco Head.
    migration = {
        name: verify_transfer(paths[new_label], name == "copy") for name in ("copy", "inherit")
    }
    write_json(
        out / "evaluation.json",
        {
            "scores": {k: score(v) for k, v in data.items()},
            "best": best_label,
            "best_stage0": new_label,
            "runs": data,
        },
    )
    write_json(out / "migration.json", migration)
    plot(args.run, out, data)
    videos(paths[best_label], out)
    write_report(
        args.report,
        data,
        best_label,
        args.run,
        out,
        migration if best_label != "source900" else None,
    )
    write_json(out / "status.json", {"state": "finished", "best": best_label})


if __name__ == "__main__":
    main()
