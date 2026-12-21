"""Frozen native MuJoCo rollout, axial-slip diagnostics and optional estimator evaluation."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from reference_source import aligned_source, TOOL_DIR


def run(args, source):
    sys.path[:0] = [str(source), str(source/"scripts")]
    import mujoco
    from evaluate import configure, FixedCommand
    from native import NativeEnvironment
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import load_actor, Actor
    from go2w_supermimic.core.motion_estimator import (MotionEstimator, horizontal_velocity, error_step,
                                                        compose, inverse)
    from go2w_supermimic.core.wheel_axial_slip import axial_velocity, wheel_kinematics, slip_cost
    from go2w_supermimic.core.precision_optimization import load_config, velocity_tracking_rewards

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = load_actor(ckpt)
    v9 = ckpt.get("actor_input_schema") == "v9_motion_270"
    if v9:
        from go2w_supermimic.core.policy import StatefulActor
        actor = StatefulActor(ckpt, "cpu")
    slip_cfg = json.loads((TOOL_DIR/"motion_estimation_config.json").read_text())["wheel_axial_slip"]
    precision = load_config(str(TOOL_DIR/"precision_optimization_config.json"))
    estimator = None
    if args.estimator:
        est = torch.load(args.estimator, map_location="cpu", weights_only=True)
        estimator = MotionEstimator(est["motion_estimator_config"]).eval()
        estimator.load_state_dict(est["motion_estimator_state_dict"])
    wheel_observer = Actor(5, (16,), True)
    control = FixedCommand()
    control.value = (0.,0.,0.)
    env = ManagerBasedRlEnv(cfg=configure(ckpt, "flat", 0, control), device="cpu")
    native = NativeEnvironment(env, Go2WBridge(env), False, True)
    model, data = native.model, native.data
    wheel_geoms = [model.geom(f"robot/{leg}_wheel_collision").id for leg in ("FL","FR","RL","RR")]
    default = torch.tensor(native.nominal, dtype=torch.float64)
    jac = np.zeros((3, model.nv))
    commands = [(0.3,0.,0.)]
    for axis, values in ((1,(.02,-.02,.05,-.05,.2,-.2)),(2,(.1,-.1,.4,-.4))):
        for value in values:
            cmd = [0.,0.,0.]
            cmd[axis] = value
            commands.append(tuple(cmd))
    commands.append((.2,.1,.25))
    if args.estimator:
        # Held-out time-varying commands and distinct reset seed.
        commands += [(0.,0.,0.),(-.15,.08,-.2)]
        for axis, values in ((0,(.01,-.01,.02,-.02,.03,-.03,.05,-.05)),
                             (1,(.01,-.01,.03,-.03)), (2,(.02,-.02,.05,-.05))):
            for value in values:
                cmd = [0.,0.,0.]
                cmd[axis] = value
                commands.append(tuple(cmd))
    summaries = []
    fixtures = []
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        with torch.no_grad(), (args.output/"samples.csv").open("x") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case","time_s","wheel","contact","slip_est_m_s",
                "slip_actual_m_s","centre_error_m","centre_velocity_error_m_s","weighted_cost",
                "linear_reward","angular_reward"])
            writer.writeheader()
            for case, cmd in enumerate(commands):
                control.value = cmd
                native.reset(seed=args.seed)
                if v9:
                    actor.reset()
                history = native.actor_initial_history(actor, cmd)
                previous = np.zeros(16)
                recurrent = estimator.initial(torch.zeros(1,53)) if estimator else None
                gt_error = torch.zeros(1,3)
                previous_pose = None
                flags, slips, actuals, costs, track, positions, velocities, gradients = [],[],[],[],[],[],[],[]
                estimator_errors = []
                low_actual_errors = []
                stop_errors = []
                restart_errors = []
                measured_velocities = []
                contact_point_errors = []
                for t in range(round(args.seconds/native.step_dt)):
                    command = cmd
                    if estimator and t >= round(args.seconds/native.step_dt)//2:
                        command = (0.,0.,0.) if t < round(args.seconds/native.step_dt)*.75 else cmd
                    if estimator:
                        native.wheel_noise_amplitude = estimator.cfg.get("wheel_velocity_noise_amplitude",.25)
                        blind = native.actor_frame(wheel_observer,previous,command)
                        native.wheel_noise_amplitude = 0.
                    # Use the observed command at the current control interval.
                    latest = native.actor_frame(actor,previous,command)
                    history = native.actor_push_history(actor,history,latest)
                    position, gravity, linear, angular, q, qd = native.state()
                    state = torch.tensor(np.r_[position[2],gravity,linear,angular,q[:12]-native.nominal,qd],
                                         dtype=torch.float64)[None]
                    rot = data.xmat[native.base].reshape(3,3)
                    centre, axis, velocity, omega = wheel_kinematics(state,default)
                    estimated = axial_velocity(state,default).numpy()[0]
                    actual = np.full(4,np.nan)
                    contact = np.zeros(4)
                    centre_error, vel_error = [],[]
                    for i,gid in enumerate(wheel_geoms):
                        body = int(model.geom_bodyid[gid])
                        point = data.geom_xpos[gid].copy()
                        world_centre = data.xpos[native.base]+rot@centre[0,i].numpy()
                        centre_error.append(np.linalg.norm(point-world_centre))
                        mujoco.mj_jac(model,data,jac,None,point,body)
                        vel_error.append(np.linalg.norm(jac@data.qvel-rot@velocity[0,i].numpy()))
                        samples = []
                        for c in data.contact:
                            if gid not in c.geom or c.efc_address < 0:
                                continue
                            other = int(c.geom[1] if c.geom[0]==gid else c.geom[0])
                            if other in native.robot_geoms:
                                continue
                            normal = c.frame[:3]
                            axis_world = rot@axis[0,i].numpy()
                            tangent = axis_world-(axis_world@normal)*normal
                            tangent /= max(np.linalg.norm(tangent),1e-9)
                            mujoco.mj_jac(model,data,jac,None,c.pos,body)
                            samples.append(float((jac@data.qvel)@tangent))
                        if samples:
                            contact[i]=1.
                            actual[i]=np.mean(samples)
                            if t >= round(args.discard/native.step_dt):
                                contact_point_errors.extend(estimated[i]-np.array(samples))
                    cost = slip_cost(state,default,torch.tensor(contact)[None],torch.zeros(1,dtype=torch.long),slip_cfg)
                    tracking = velocity_tracking_rewards(state,torch.tensor([command],dtype=state.dtype),precision,
                                                           torch.zeros(1,dtype=torch.long))
                    weighted = float(cost)*slip_cfg["weight"]
                    if estimator:
                        old_command = recurrent[:,70:73]
                        recurrent, delta, _ = estimator(blind,recurrent,torch.tensor([t==0]))
                        pose = torch.tensor([[position[0],position[1],np.arctan2(rot[1,0],rot[0,0])]],dtype=torch.float32)
                        if previous_pose is not None:
                            gt_delta = compose(inverse(previous_pose),pose)
                            gt_error = error_step(gt_error,gt_delta,old_command,blind[:,-3:],
                                                  torch.ones(1,1,dtype=torch.bool),.02,estimator.cfg["motion_error"])
                            velocity_gt = horizontal_velocity(state.float())
                            error = torch.cat((recurrent[:,64:66]-velocity_gt,
                                compose(inverse(gt_delta),delta),recurrent[:,67:70]-gt_error),-1).numpy()[0]
                            if t >= round(args.discard/native.step_dt):
                                estimator_errors.append(error)
                                speed = float(velocity_gt.norm())
                                if .01 <= speed <= .05:
                                    low_actual_errors.append(error)
                            is_zero = max(abs(v) for v in command) <= 1e-6
                            if is_zero:
                                stop_errors.append(recurrent[:,67:70].abs().max().item())
                            elif old_command.abs().max() <= 1e-6:
                                restart_errors.append(recurrent[:,67:70].abs().max().item())
                        previous_pose = pose
                    if t >= round(args.discard/native.step_dt):
                        if t % 50 == 0:
                            fixtures.append((state.float(), torch.tensor(contact, dtype=torch.float32)[None], default.float()))
                        measured_velocities.append([linear[0],linear[1],angular[2]])
                        flags.append(contact)
                        slips.append(estimated)
                        actuals.append(actual)
                        costs.append(weighted)
                        track.append([float(tracking["track_linear_velocity"]),float(tracking["track_angular_velocity"])])
                        positions.append(q[:12].copy())
                        velocities.append(qd[:12].copy())
                        gradients.append((centre_error,vel_error))
                        for i in range(4):
                            writer.writerow(dict(case=case,time_s=t*native.step_dt,wheel=i,contact=int(contact[i]),
                                slip_est_m_s=estimated[i],slip_actual_m_s=actual[i],
                                centre_error_m=centre_error[i],centre_velocity_error_m_s=vel_error[i],
                                weighted_cost=weighted,linear_reward=track[-1][0],angular_reward=track[-1][1]))
                    previous = actor(history)[0].numpy()
                    native.step(previous)
                flags, slips, actuals = map(np.asarray,(flags,slips,actuals))
                valid=flags.astype(bool)
                error=slips-actuals
                def rms(values):
                    return float(np.sqrt(np.mean(np.asarray(values)**2))) if len(values) else None
                row=dict(command=cmd,samples=len(flags),contact_fraction=flags.mean(0).tolist(),
                         slip_rmse_m_s=rms(slips[valid]),
                         actual_contact_rmse_m_s=rms(actuals[valid]),
                         approximation_rmse_m_s=rms(error[valid]),
                         contact_point_rmse_m_s=rms(contact_point_errors),
                         wheel_slip_rmse_m_s=[rms(slips[valid[:,i],i]) for i in range(4)],
                         wheel_actual_rmse_m_s=[rms(actuals[valid[:,i],i]) for i in range(4)],
                         actual_distance_m=(np.nansum(np.abs(actuals),axis=0)*native.step_dt).tolist(),
                         actual_velocity_mean=np.mean(measured_velocities,axis=0).tolist(),
                         distance_m=(np.abs(slips)*flags).sum(0).tolist(),
                         airborne_s=((1-flags).sum(0)*native.step_dt).tolist(),
                         transitions=np.abs(np.diff(flags,axis=0)).sum(0).tolist(),
                         leg_range_rad=np.ptp(positions,axis=0).tolist(),
                         leg_velocity_rms_rad_s=float(np.sqrt(np.mean(np.asarray(velocities)**2))),
                         weighted_slip_mean=float(np.mean(costs)),tracking_mean=np.mean(track,axis=0).tolist(),
                         centre_max_error_m=float(np.max(np.asarray(gradients)[:,0])),
                         centre_velocity_max_error_m_s=float(np.max(np.asarray(gradients)[:,1])))
                row["distance_m"]=[v*native.step_dt for v in row["distance_m"]]
                if estimator_errors:
                    errors = np.asarray(estimator_errors)
                    row["estimator_rmse"] = np.sqrt(np.mean(errors**2,axis=0)).tolist()
                    row["estimator_bias"] = errors.mean(axis=0).tolist()
                    row["estimator_samples"] = len(errors)
                    row["actual_low_speed_samples"] = len(low_actual_errors)
                    row["actual_low_speed_rmse"] = (np.sqrt(np.mean(np.asarray(low_actual_errors)**2,axis=0)).tolist()
                                                     if low_actual_errors else None)
                    row["actual_low_speed_bias"] = (np.asarray(low_actual_errors).mean(axis=0).tolist()
                                                     if low_actual_errors else None)
                    row["zero_command_max_error"] = max(stop_errors,default=0.)
                    row["restart_max_error"] = max(restart_errors,default=0.)
                summaries.append(row)
                print(json.dumps(row),flush=True)
    finally:
        native.close()
    if fixtures:
        torch.save({"state":torch.cat([v[0] for v in fixtures]), "contact":torch.cat([v[1] for v in fixtures]),
                    "default_q":fixtures[0][2]}, args.output/"physical_states.pt")
    (args.output/"summary.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--estimator",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--seconds",type=float,default=10.)
    parser.add_argument("--discard",type=float,default=2.)
    parser.add_argument("--seed",type=int,default=2026)
    args=parser.parse_args()
    if not 0 <= args.discard < args.seconds:
        parser.error("Use 0 <= discard < seconds")
    with aligned_source(args.reference,accelerated=True,optimization_config=TOOL_DIR/"precision_optimization_config.json",
                        motion_estimation_config=TOOL_DIR/"motion_estimation_config.json") as source:
        run(args,source)


if __name__ == "__main__":
    main()
