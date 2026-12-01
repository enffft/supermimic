"""Compare M1 ball-scene physics in mjlab and UniLab."""

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mujoco
import numpy as np
import torch


def export_scene(dataset, directory, assist_hold=False):
    from supermimic.sugarv2.ball_teacher import TeacherTask, motor_envelope, reference_split

    _, scene, _, learn, _ = reference_split(dataset, 42)
    task = TeacherTask(learn[:1], scene, "cuda:0", 42, 1, motor_envelope(learn),
                       deterministic=True, assist_hold=assist_hold)
    try:
        env = task.env
        env.reset()
        sim = env.sim
        xml = directory / "scene.xml"
        env.scene.write(directory)
        mujoco.MjModel.from_xml_path(str(xml))
        mujoco.mj_saveLastXML(str(xml), sim.mj_model)
        qpos = sim.data.qpos[0].cpu().numpy().copy()
        qvel = sim.data.qvel[0].cpu().numpy().copy()
        controls = []
        for frame in range(len(learn[0].root)):
            action = task.data["control"][:, frame]
            env.action_manager.process_action(action)
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            controls.append(sim.data.ctrl[0].cpu().numpy().copy())
        np.savez(directory / "input.npz", qpos=qpos, qvel=qvel, ctrl=np.stack(controls))
        cfg = sim.cfg
        (directory / "simulation.json").write_text(json.dumps(dict(
            sim_dt=sim.mj_model.opt.timestep, decimation=env.cfg.decimation,
            nconmax=cfg.nconmax, njmax=cfg.njmax,
            mjlab=dict(mujoco=vars(cfg.mujoco), contact_sensor_maxmatch=cfg.contact_sensor_maxmatch,
                       broadphase=cfg.broadphase, broadphase_filter=cfg.broadphase_filter,
                       graph_conditional=cfg.graph_conditional),
        ), indent=2) + "\n")
    finally:
        task.env.close()


def benchmark(args):
    config = json.loads((args.scene / "simulation.json").read_text())
    xml = str((args.scene / "scene.xml").resolve())
    device = "cpu" if args.backend == "unilab-cpu" else "cuda:0"
    with np.load(args.scene / "input.npz", allow_pickle=False) as inputs:
        qpos, qvel, ctrl = (torch.as_tensor(inputs[key], device=device) for key in ("qpos", "qvel", "ctrl"))
    qpos = qpos.repeat(args.envs, 1)
    qvel = qvel.repeat(args.envs, 1)
    ctrl = ctrl[:, None].repeat(1, args.envs, 1)
    decimation = config["decimation"]
    capacity = dict(nconmax=config["nconmax"], njmax=config["njmax"])
    backend = None
    if args.backend == "mjlab":
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        options = config["mjlab"]
        options["mujoco"] = MujocoCfg(**options["mujoco"])
        sim = Simulation(args.envs, SimulationCfg(**options, **capacity), mujoco.MjModel.from_xml_path(xml))

        def state():
            return sim.data.qpos, sim.data.qvel

        def reset():
            sim.reset()
            sim.data.qpos.copy_(qpos)
            sim.data.qvel.copy_(qvel)
            sim.forward()

        def step(control):
            sim.data.ctrl.copy_(control)
            for _ in range(decimation):
                sim.step()
    else:
        from unilab.base.backend_factory import create_backend
        from unilab.base.scene import SceneCfg

        params = {"cpu_ids": args.cpu_ids} if device == "cpu" else capacity
        physics = "mujoco" if device == "cpu" else "mjwarp"
        backend = create_backend(physics, SceneCfg(model_file=xml), args.envs, config["sim_dt"],
                                 base_name="robot/BASE_LINK", **params)
        backend.materialize()
        ids = torch.arange(args.envs, device=device)

        def state():
            views = backend.get_state_views(("qpos", "qvel"))
            return views["qpos"], views["qvel"]

        def reset():
            backend.set_state_tensor(ids, qpos, qvel)

        def step(control):
            backend.step_tensor(control, nsteps=decimation)

    try:
        count = args.steps
        if args.warmup > len(ctrl) or count > len(ctrl):
            raise ValueError(f"The reference contains {len(ctrl)} controls")
        reset()
        for control in ctrl[:args.warmup]:
            step(control)
        elapsed = []
        poses = []
        for _ in range(args.repeats):
            reset()
            if device != "cpu":
                torch.cuda.synchronize()
            start = perf_counter()
            for control in ctrl[:count]:
                step(control)
            if device != "cpu":
                torch.cuda.synchronize()
            elapsed.append(perf_counter() - start)
            poses.append([item[0].tolist() for item in state()])
        packages = ["mujoco", "mujoco-warp", "warp-lang", "torch"]
        if args.backend != "mjlab":
            packages.extend(("unilab", "unisim-core"))
        return dict(backend=args.backend, envs=args.envs, steps=count, dt=config["sim_dt"] * decimation,
                    device=device, gpu=torch.cuda.get_device_name() if device != "cpu" else None,
                    cpu_ids=args.cpu_ids, elapsed_s=elapsed,
                    control_transitions_s=args.envs * count / median(elapsed),
                    versions={package: metadata.version(package) for package in packages},
                    final_qpos=poses[-1][0], final_qvel=poses[-1][1])
    finally:
        if backend is not None:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export the existing ball-task scene and a control trace")
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--assist-hold", action="store_true", help="Include the inactive carry constraint")
    measure = commands.add_parser("measure", help="Replay the trace through one physics backend")
    measure.add_argument("--backend", choices=("mjlab", "unilab", "unilab-cpu"), required=True)
    measure.add_argument("--cpu-ids", type=int, nargs="+", help="Pin the MuJoCo CPU pool to these cores")
    measure.add_argument("--envs", type=int, default=512)
    measure.add_argument("--steps", type=int, default=128)
    measure.add_argument("--warmup", type=int, default=32)
    measure.add_argument("--repeats", type=int, default=3)
    measure.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "export":
        args.scene.mkdir(parents=True, exist_ok=False)
        export_scene(args.dataset, args.scene, args.assist_hold)
    else:
        if min(args.envs, args.steps, args.warmup, args.repeats) < 1:
            parser.error("Environment count, steps, warmup and repeats must be positive")
        if args.cpu_ids is not None and args.backend != "unilab-cpu":
            parser.error("--cpu-ids requires --backend unilab-cpu")
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        result = benchmark(args)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
        print(f"{args.backend}: {result['control_transitions_s']:.1f} control transitions/s")


if __name__ == "__main__":
    main()
