"""Single-seed evaluation of the extended V8 stairs and platform courses."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class TerrainCase:
    name: str
    kind: str
    level: int
    height_m: float
    vx: float
    distance_m: float

    @property
    def timeout_s(self):
        return max(15., 2. * self.distance_m / abs(self.vx) + 5.)


CASES = (
    TerrainCase("stair_up_25cm_vx010", "up", 7, .25, .10, 2.8),
    TerrainCase("stair_up_25cm_vx030", "up", 7, .25, .30, 2.8),
    TerrainCase("stair_up_25cm_vx050", "up", 7, .25, .50, 2.8),
    TerrainCase("stair_down_25cm_vx010", "down", 7, .25, .10, 2.8),
    TerrainCase("stair_down_25cm_vx050", "down", 7, .25, .50, 2.8),
    TerrainCase("platform_30cm_vx030", "platform", 7, .30, .30, 5.4),
    TerrainCase("platform_35cm_vx030", "platform", 8, .35, .30, 5.4),
    TerrainCase("platform_40cm_vx030", "platform", 9, .40, .30, 5.4),
)


def make_cfg(checkpoint, case, control, *, disable_front_sensor_collision=None):
    from go2w_supermimic.core.policy import checkpoint_wheel_vel
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg
    from play_keyboard import keyboard_command_cfg

    precision_path=checkpoint["config"].get("precision_optimization_config","")
    precision=load_config(precision_path) if precision_path and Path(precision_path).is_file() else load_config(
        Path(__file__).with_name("precision_optimization_config.json"))
    collision=precision['collision']
    disabled=(collision['disable_front_sensor_collision'] if disable_front_sensor_collision is None
              else disable_front_sensor_collision)
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=checkpoint["history"],
        seed=checkpoint["config"]["seed"], revision=8,
        actor_wheel_vel=checkpoint_wheel_vel(checkpoint),
        disable_front_sensor_collision=disabled,
    )
    cfg.terminations['illegal_nonwheel_contact'].params.update(
        light_force_threshold=collision['light_force_threshold_n'],
        severe_force_threshold=collision['severe_force_threshold_n'],
        terminate_on_severe=collision['terminate_on_severe'],
        terminate_on_light=collision['terminate_on_light'])
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 512)
    cfg.sim.njmax = max(cfg.sim.njmax or 0, 2048)
    generator = cfg.scene.terrain.terrain_generator
    generator.num_rows = 1
    generator.difficulty_range = (case.level / 9., case.level / 9.)
    generator.sub_terrains = {case.kind: generator.sub_terrains[case.kind]}
    cfg.auto_reset = False
    cfg.episode_length_s = case.timeout_s + .1
    cfg.commands["twist"] = keyboard_command_cfg(control)
    cfg.events["reset_base"].params["pose_range"].update(
        x=(-.1, .1), y=(-.1, .1), yaw=(-.08, .08))
    cfg.viewer.width, cfg.viewer.height = 640, 480
    return cfg


def run_case(env, bridge, actor, control, case, seed):
    import mujoco
    from go2w_supermimic.core.stair_curriculum import stair_pass

    control.value = (case.vx, 0., 0.)
    obs, _ = env.reset(seed=seed)
    robot = bridge.robot
    origins = env.scene.env_origins
    wheel_bodies, _ = robot.find_bodies(
        tuple(f"{leg}_wheel_link" for leg in ("FL", "FR", "RL", "RR")),
        preserve_order=True,
    )
    wheel_contacts = torch.zeros(4, dtype=torch.bool, device=env.device)
    platform_seen_top = False
    trace = []
    front_sensor_contact = None
    first_contact_by_front_geom = {}
    first_nonwheel_geom_contact = None
    model=env.sim.mj_model
    static_data=mujoco.MjData(model)
    mujoco.mj_forward(model,static_data)
    robot_body_ids=set(int(x) for x in bridge.robot.indexing.body_ids.cpu().tolist())
    wheel_body_ids=set(int(x) for x in bridge.robot.indexing.body_ids[wheel_bodies].cpu().tolist())
    body_names={i:(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or f"body_{i}")
                for i in range(model.nbody)}
    def geom_record(gid):
        gid=int(gid); bid=int(model.geom_bodyid[gid])
        return {"geom_id":gid,"geom_name":mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,gid) or f"geom_{gid}",
                "body_id":bid,"body_name":body_names[bid],"size":model.geom_size[gid].tolist(),
                "local_pos":model.geom_pos[gid].tolist(),"type":int(model.geom_type[gid]),
                "contype":int(model.geom_contype[gid]),"conaffinity":int(model.geom_conaffinity[gid])}
    platform_top_boxes=[]
    for gid in range(model.ngeom):
        bid=int(model.geom_bodyid[gid])
        center=static_data.geom_xpos[gid]
        size=model.geom_size[gid]
        top=float(center[2]+size[2])
        if (body_names[bid]=="terrain" and model.geom_type[gid]==mujoco.mjtGeom.mjGEOM_BOX
            and abs(top-case.height_m)<.01 and size[0]>=.2 and size[1]>=2.):
            platform_top_boxes.append({"geom_id":gid,"name":mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,gid),
                "center_world_m":center.tolist(),"half_size_m":size.tolist(),"top_m":top})
    success_time = None
    fall = collision = channel_exit = False
    steps = math.ceil(case.timeout_s / env.step_dt)
    recovery_steps = math.ceil(3. / env.step_dt)

    with torch.no_grad():
        for step in range(steps):
            action = actor(obs["actor"])
            obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
            d = robot.data
            offset = d.root_link_pos_w - origins
            contacts = bridge.contacts()[:, :4] > 0
            wheel_contacts |= contacts[0]
            land = bool(contacts[0].sum() >= 2)
            if case.kind in ("up", "down"):
                level = torch.tensor([case.level], dtype=torch.long, device=env.device)
                up = torch.tensor([case.kind == "up"], dtype=torch.bool, device=env.device)
                passed = land and bool(stair_pass(offset, d.projected_gravity_b, level, up)[0])
            else:
                wheels = d.body_link_pos_w[0, wheel_bodies]
                on_platform=[]
                for wheel in wheels:
                    on_platform.append(any(
                        abs(float(wheel[0])-box['center_world_m'][0]) <= box['half_size_m'][0]
                        and abs(float(wheel[1])-box['center_world_m'][1]) <= box['half_size_m'][1]
                        and abs(float(wheel[2])-(box['top_m']+.086)) <= .12
                        for box in platform_top_boxes))
                all_wheels_on_top = all(on_platform)
                body_cleared = bool(offset[0, 2] >= case.height_m + .25)
                platform_seen_top |= all_wheels_on_top and body_cleared
                passed = (platform_seen_top and land and bool(offset[0, 0].abs() > 5.4)
                          and bool(offset[0, 1].abs() < 6.5))

            if passed and success_time is None:
                success_time = (step + 1) * env.step_dt
            fall |= bool(env.termination_manager.get_term("fell_over")[0])
            collision |= bool(env._nonwheel_hit[0])
            channel_exit |= bool(env.termination_manager.get_term("course_exit")[0])
            if front_sensor_contact is None or first_nonwheel_geom_contact is None:
                raw=env.sim.wp_data.contact
                pairs=raw.geom.numpy(); worlds=raw.worldid.numpy(); positions=raw.pos.numpy()
                present=(pairs[:,0]>=0)&(pairs[:,1]>=0)
                for index in present.nonzero()[0]:
                    if max(int(pairs[index,0]),int(pairs[index,1])) >= model.ngeom:
                        continue
                    pair=[geom_record(pairs[index,0]),geom_record(pairs[index,1])]
                    names=(pair[0]['geom_name'],pair[1]['geom_name'])
                    event={"time_s":(step+1)*env.step_dt,"geom1":pair[0],"geom2":pair[1],
                           "world_id":int(worlds[index]),
                           "contact_position_world_m":positions[index].tolist(),
                           "nonwheel_sensor_peak_force_n":float(env._nonwheel_peak[0])}
                    if front_sensor_contact is None and any(name.rsplit('/',1)[-1].startswith('front_sensor_') for name in names):
                        front_sensor_contact=event
                    for geom in pair:
                        short_name=geom['geom_name'].rsplit('/',1)[-1]
                        if short_name.startswith('front_sensor_'):
                            first_contact_by_front_geom.setdefault(short_name,event)
                    bodies={pair[0]['body_id'],pair[1]['body_id']}
                    if (first_nonwheel_geom_contact is None
                        and bodies & (robot_body_ids-wheel_body_ids)
                        and any(body not in robot_body_ids for body in bodies)):
                        first_nonwheel_geom_contact=event
                    if front_sensor_contact is not None and first_nonwheel_geom_contact is not None: break
            trace.append({
                "time_s": (step + 1) * env.step_dt,
                "position_local_m": offset[0].tolist(),
                "velocity_body": [*d.root_link_lin_vel_b[0, :2].tolist(),
                                  float(d.root_link_ang_vel_b[0, 2])],
                "gravity_body": d.projected_gravity_b[0].tolist(),
                "wheel_contact": contacts[0].tolist(),
                "wheel_velocity_rad_s": d.joint_vel[0, bridge.wheels].tolist(),
                "leg_position_rad": d.joint_pos[0, bridge.legs].tolist(),
                "leg_velocity_rad_s": d.joint_vel[0, bridge.legs].tolist(),
                "action": action[0].tolist(),
                "nonwheel_peak_n": float(env._nonwheel_peak[0]),
                "passed_so_far": passed or success_time is not None,
            })
            if fall or collision or channel_exit or bool(truncated[0]):
                break
            if success_time is not None and len(trace) >= round(success_time / env.step_dt) + recovery_steps:
                break

    elapsed = trace[-1]["time_s"] if trace else 0.
    progress = (trace[-1]["position_local_m"][0] - trace[0]["position_local_m"][0]
                if len(trace) > 1 else 0.)
    passed = success_time is not None and not (fall or collision)
    outcome = ("pass" if passed else "fall" if fall else "nonwheel_collision" if collision
               else "course_exit" if channel_exit else "budget_exhausted")
    if not passed and trace:
        last10 = [r for r in trace if r["time_s"] >= max(0., elapsed - 10.)]
        moved = (last10[-1]["position_local_m"][0] - last10[0]["position_local_m"][0]
                 if len(last10) > 1 else 0.)
        speed = sum(abs(r["velocity_body"][0]) for r in last10) / max(1, len(last10))
        if elapsed >= min(20., case.timeout_s) and abs(moved) < .08 and speed < .03:
            outcome = "stuck"
    return {
        **asdict(case), "timeout_s": case.timeout_s, "seed": seed,
        "passed": bool(passed), "outcome": outcome, "duration_s": elapsed,
        "crossing_s": success_time, "forward_progress_m": progress,
        "fall": bool(fall), "nonwheel_collision": bool(collision),
        "course_exit": bool(channel_exit), "wheel_contacts_ever": wheel_contacts.tolist(),
        "peak_nonwheel_force_n": max((r["nonwheel_peak_n"] for r in trace), default=0.),
        "first_front_sensor_contact":front_sensor_contact,
        "first_contact_by_front_geom":first_contact_by_front_geom,
        "first_nonwheel_geom_contact":first_nonwheel_geom_contact,
        "front_sensor_collision_geoms":[
            geom_record(i) for i in range(model.ngeom)
            if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "").rsplit("/",1)[-1]
            in ("front_sensor_cylinder_collision","front_sensor_sphere_collision")],
        "platform_top_boxes":platform_top_boxes,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", nargs="*", choices=[case.name for case in CASES])
    collision_group=parser.add_mutually_exclusive_group()
    collision_group.add_argument("--disable-front-sensor-collision",dest="disable_front_sensor_collision",
                                 action="store_true",default=None,
                                 help="Disable the two named front sensor geoms for a paired ideal-chassis check")
    collision_group.add_argument("--enable-front-sensor-collision",dest="disable_front_sensor_collision",
                                 action="store_false",
                                 help="Keep the original front sensor collisions for a paired control run")
    parser.set_defaults(disable_front_sensor_collision=None)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)

    from training_acceleration import ordered_physics
    from reference_source import aligned_source

    with ordered_physics("queued", args.device):
        with aligned_source(args.reference, accelerated=True,
                            optimization_config=Path(__file__).with_name("precision_optimization_config.json")) as source:
            sys.path[:0] = [str(source), str(source / "scripts")]
            from go2w_supermimic.core.bridge import Go2WBridge
            from go2w_supermimic.core.policy import load_actor
            from mjlab.envs import ManagerBasedRlEnv
            from evaluate import FixedCommand

            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if checkpoint["config"].get("terrain_revision") != 8:
                raise ValueError("Extended terrain evaluation requires a V8 checkpoint")
            actor = load_actor(checkpoint, args.device)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            records = []
            selected_cases = CASES if args.cases is None else tuple(
                case for case in CASES if case.name in set(args.cases)
            )
            with args.output.open("w") as output:
                for case in selected_cases:
                    control = FixedCommand()
                    cfg = make_cfg(checkpoint, case, control,
                                   disable_front_sensor_collision=args.disable_front_sensor_collision)
                    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
                    try:
                        bridge = Go2WBridge(env)
                        if checkpoint["env_action_order"] != bridge.to_env or abs(checkpoint["dt"] - env.step_dt) > 1e-8:
                            raise RuntimeError("Checkpoint action order or control timestep mismatch")
                        result = run_case(env, bridge, actor, control, case, args.seed)
                        result["checkpoint_step"] = int(checkpoint["step"])
                        result["checkpoint"] = str(args.checkpoint.resolve())
                        result["trace_file"] = str(args.output.resolve())
                        output.write(json.dumps(result, allow_nan=False) + "\n")
                        output.flush()
                        records.append({k: v for k, v in result.items() if k != "trace"})
                        print(f"{case.name}: {result['outcome']} in {result['duration_s']:.2f}s, "
                              f"progress {result['forward_progress_m']:.2f}m", flush=True)
                    finally:
                        env.close()
            summary_path = args.output.with_suffix(".summary.json")
            summary_path.write_text(json.dumps({
                "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": int(checkpoint["step"]),
                "seed": args.seed, "reference_commit": "9d15569a8e7d688eda27b3ed2ae14315ea90bbd2",
                "terrain_revision": 8, "backend": "MJLab/MuJoCo Warp queued FP32",
                "timeout_rule": "max(15, 2*distance/abs(vx)+5) seconds",
                "summary": [{k: v for k, v in r.items() if k != "trace"} for r in records],
            }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
