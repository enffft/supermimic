"""Reproducible command sampling audit and mixed-world visual check."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import torch

from .curriculum import COMMAND_TYPES, STANDING, VelocitySampler
from .env import RslGo2Env, make_env
from .model import build_model
from .train import write_json


def audit_commands(settings, *, samples, seed, device, output):
    if samples <= 0:
        raise ValueError("Command sample size must be positive")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import LogNorm

    sampler = VelocitySampler(settings["loco"], device)
    command, category, low = sampler.sample(
        samples, torch.Generator(device=device).manual_seed(seed)
    )
    velocity, category, low = (item.cpu().numpy() for item in (command, category, low))
    names = ("vx", "vy", "wz")
    positive, negative, zero = velocity > 0, velocity < 0, velocity == 0
    axis_only = np.count_nonzero(velocity, axis=1) == 1
    observed_low = (
        (category != STANDING)
        & (np.linalg.norm(velocity[:, :2], axis=1) <= sampler.linear[1] + 1e-7)
        & (np.abs(velocity[:, 2]) <= sampler.angular[1] + 1e-7)
    )
    edges = [np.linspace(*span, 31) for span in sampler.bounds.cpu().numpy()]
    result = {
        "samples": samples,
        "device": device,
        "seed": seed,
        "category_fraction": {
            name: float((category == i).mean()) for i, name in enumerate(COMMAND_TYPES)
        },
        "sign_fraction": {
            name: {
                "negative": float(negative[:, i].mean()),
                "zero": float(zero[:, i].mean()),
                "positive": float(positive[:, i].mean()),
            }
            for i, name in enumerate(names)
        },
        "intentional_low_fraction_of_nonstanding": float(low.sum() / (category != STANDING).sum()),
        "observed_low_fraction_of_nonstanding": float(
            observed_low.sum() / (category != STANDING).sum()
        ),
        "nonstanding_zero_commands": int(np.sum((category != STANDING) & zero.all(axis=1))),
        "pure_fraction": {
            "backward": float((axis_only & negative[:, 0]).mean()),
            "lateral_left": float((axis_only & positive[:, 1]).mean()),
            "lateral_right": float((axis_only & negative[:, 1]).mean()),
            "turning_positive": float((axis_only & positive[:, 2]).mean()),
            "turning_negative": float((axis_only & negative[:, 2]).mean()),
        },
        "histograms": {
            name: {
                "edges": edges[i].tolist(),
                "counts": np.histogram(velocity[:, i], bins=edges[i])[0].tolist(),
            }
            for i, name in enumerate(names)
        },
    }
    xy = np.histogram2d(velocity[:, 0], velocity[:, 1], bins=edges[:2])[0]
    result["vx_vy"] = {
        "vx_edges": edges[0].tolist(),
        "vy_edges": edges[1].tolist(),
        "counts_vx_by_vy": xy.astype(int).tolist(),
    }

    output = Path(output)
    write_json(output, result)
    fig = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flatten()
    for i, name in enumerate(names):
        axes[i].hist(velocity[:, i], bins=edges[i], color="#216b85")
        axes[i].set(
            xlabel=f"{name} ({'rad/s' if i == 2 else 'm/s'})", ylabel="Samples", yscale="log"
        )
    mesh = axes[3].pcolormesh(
        edges[0],
        edges[1],
        np.ma.masked_equal(xy.T, 0),
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=xy.max()),
    )
    axes[3].set(xlabel="vx (m/s)", ylabel="vy (m/s)")
    fig.colorbar(mesh, ax=axes[3], label="Samples per bin")
    fig.savefig(output.with_suffix(".png"), dpi=160)
    return result


def preview_mixed(output, *, seed, bank_path):
    from PIL import Image, ImageDraw

    env = make_env(num_envs=12, phase="button", seed=seed, reset_kind=2, bank_path=bank_path)
    try:
        vector = RslGo2Env(env)
        vector.get_observations()
        task = env.task
        mani = task.rows[task.mode][:3]
        rows = torch.cat((task.rows[~task.mode][:1], mani))
        task.terrain_level[mani] = torch.tensor([0, 3, 6], device=env.device)
        env.reset(rows)
        vector.step(torch.zeros(env.num_envs, 12, device=env.device))
        # Use the actual selected worlds after an mjwarp step. The CPU MJCF is
        # a detached renderer with the matching scene geometry.
        p, v = (x.cpu().numpy() for x in task.qstate())
        levels = task.terrain_level[rows].tolist()
        indices = task.key_index[rows].tolist()
        sheet = Image.new("RGB", (1440, 740), "#172530")
        draw = ImageDraw.Draw(sheet)
        cases = []
        with TemporaryDirectory(prefix="go2-preview-") as directory:
            for i, row in enumerate(rows.tolist()):
                key = None if i == 0 else task.bank.keys[indices[i]]
                model, _ = build_model(
                    task.config, Path(directory) / "view.xml", key, dt=env.physics_dt, visual=True
                )
                data = mj.MjData(model)
                data.qpos[:] = p[row, : model.nq]
                data.qvel[:] = v[row, : model.nv]
                mj.mj_forward(model, data)
                camera = mj.MjvCamera()
                camera.azimuth, camera.elevation, camera.distance = 47, -17, 1.62
                if key is None:
                    camera.lookat[:] = p[row, :3] + np.array((0.08, 0.0, -0.06))
                else:
                    cap = data.xpos[model.body("button_0").id]
                    camera.lookat[:] = p[row, :3] * 0.67 + cap * 0.33
                option = mj.MjvOption()
                option.geomgroup[3] = 0
                with mj.Renderer(model, width=720, height=340) as renderer:
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    frame = Image.fromarray(renderer.render())
                x, y = (i % 2) * 720, (i // 2) * 370
                label = (
                    "Locomotion | flat"
                    if key is None
                    else (
                        f"Manipulation | {key.slope} deg | button {key.distance:.2f} m along surface"
                    )
                )
                draw.text((x + 12, y + 8), label, fill="white")
                sheet.paste(frame, (x, y + 30))
                cases.append(
                    {
                        "world": row,
                        "mode": "loco" if key is None else "mani",
                        "level": levels[i],
                        "slope": key.slope if key else 0,
                        "along_surface_m": key.distance if key else None,
                    }
                )
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output)
        write_json(output.with_suffix(".json"), cases)
        return cases
    finally:
        env.close()
