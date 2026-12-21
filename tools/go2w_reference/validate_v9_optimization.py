"""Validate V9 recurrent anchors, adaptive rewards and compiled training kernels."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

from reference_source import TOOL_DIR, aligned_source
from validate_execution_modes import compare, flatten, run_critic


def anchor_validation(args, config):
    from go2w_supermimic.core.motion_estimator import MotionEstimator, MotionReplay, actor_features, latest_frame
    from go2w_supermimic.core.policy import Actor, push_history, load_actor
    from go2w_supermimic.core.replay import Replay
    from go2w_supermimic.core.bridge import Go2WBridge
    from evaluate import configure, FixedCommand
    from native import NativeEnvironment
    from mjlab.envs import ManagerBasedRlEnv

    # Native physical states collected by the frozen 145k policy.
    ckpt = torch.load(args.legacy, map_location="cpu", weights_only=True)
    legacy = load_actor(ckpt)
    ctrl = FixedCommand()
    ctrl.value = (.1, 0., 0.)
    env = ManagerBasedRlEnv(cfg=configure(ckpt, "flat", 0, ctrl), device="cpu")
    native = NativeEnvironment(env, Go2WBridge(env), False, True)
    estimator = MotionEstimator(config)
    # Expose a sustained deficit independently of any learned estimator accuracy.
    for p in estimator.velocity.parameters():
        p.data.zero_()
    actor = Actor(5, (512, 256, 128), True, motion_estimation=True)
    replay = Replay(160, 2, "cpu")
    motion = MotionReplay(replay, config)
    online = estimator.initial(torch.zeros(2, 53))
    prev = torch.zeros(16).numpy()
    history = torch.zeros(2, 265)
    episodes = torch.zeros(2, dtype=torch.long)
    rows = []
    # Use the same real frame for two independent recurrent streams, with a
    # deliberately different reset schedule to exercise episode masking.
    try:
        native.reset(seed=2026)
        legacy_hist = native.actor_initial_history(legacy, ctrl.value)
        with torch.no_grad():
            for t in range(560):
                command = (.02, 0., 0.) if t < 300 else (0., 0., 0.) if t < 350 else (.1, .02, .1)
                ctrl.value = command
                old_frame = native.actor_frame(legacy, prev, command)
                legacy_hist = native.actor_push_history(legacy, legacy_hist, old_frame)
                full_frame = native.actor_frame(actor, prev, command).expand(2, -1).clone()
                reset = torch.tensor([t == 0 or t == 430, t == 0 or t == 210])
                episodes += reset.long()
                history = push_history(history, full_frame, 5, actor_wheel_vel=True)
                motion.add(full_frame, torch.zeros(2, 2), torch.zeros(2, 3), torch.zeros(2, 3),
                           episodes, reset, online, 0)
                online, _, _ = estimator(full_frame, online, reset)
                replay.add(**{k: torch.zeros_like(v[0]) for k, v in replay.data.items()})
                if t in (149, 209, 299, 300, 349, 350, 429, 430, 559):
                    times = torch.full((2,), (replay.cursor-1)%replay.length, dtype=torch.long)
                    envs = torch.arange(2)
                    new = motion.seed(estimator, times, envs)
                    torch.testing.assert_close(new, online, atol=2e-7, rtol=1e-6)
                    idx, valid = motion.indices(times, envs, config["burn_in"]+1)
                    old = estimator.initial(full_frame)
                    for i in range(idx.shape[1]):
                        old, _, _ = estimator(motion.frames[idx[:, i], envs], old, ~valid[:, i])
                        old = old.masked_fill(~valid[:, i, None], 0.)
                    def errors(candidate):
                        delta = candidate-online
                        return dict(hidden_rmse=float(delta[:, :64].square().mean().sqrt()),
                                    velocity_rmse=float(delta[:, 64:66].square().mean().sqrt()),
                                    position_rmse=float(delta[:, 67:69].square().mean().sqrt()),
                                    yaw_rmse=float(delta[:, 69].square().mean().sqrt()),
                                    action_rmse=float((actor(actor_features(history, candidate))-actor(actor_features(history, online))).square().mean().sqrt()))
                    rows.append(dict(step=t, old=errors(old), anchored=errors(new),
                                     online_error=online[:, 67:70].tolist()))
                prev = legacy(legacy_hist)[0].numpy()
                # Low-speed command while stationary, then genuine policy locomotion.
                if t < 300:
                    prev[:] = 0.
                native.step(prev)
            # Explicit version-staleness measurement using real collected frames.
        times = torch.full((2,), (replay.cursor-1)%replay.length, dtype=torch.long)
        envs = torch.arange(2)
        optimizer = torch.optim.Adam(estimator.parameters(), lr=1e-4)
        stale = []
        for update in range(1, 11):
            loss = motion.loss(estimator).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if update in (1, 5, 10):
                with torch.no_grad():
                    candidate = motion.seed(estimator, times, envs, update)
                    # Longest available recorded history, using its prior anchor.
                    long_cfg = {**motion.cfg, "burn_in": replay.size-1}
                    saved = motion.cfg
                    motion.cfg = long_cfg
                    long = motion.seed(estimator, times, envs, update)
                    motion.cfg = saved
                    stale.append(dict(updates=update, state_rmse=float((candidate-long).square().mean().sqrt()),
                                      error_rmse=float((candidate[:, 67:70]-long[:, 67:70]).square().mean().sqrt())))
    finally:
        native.close()
    return {"real_trace": rows, "stale_anchor_vs_longest_available": stale}


def reward_validation(config, precision):
    from go2w_supermimic.core.adaptive_leg_motion import scales
    from go2w_supermimic.core.rolling_rewards import rolling_costs
    from go2w_supermimic.core.terrain_posture import posture_cost
    from go2w_supermimic.core.imagine import reward_terms
    from go2w_supermimic.core.precision_optimization import TERRAIN_TYPES
    precision = {**precision, "adaptive_leg_motion": config["adaptive_leg_motion"]}
    state = torch.zeros(9, 38)
    state[:, 0] = .45
    state[:, 3] = -1.
    state[:, 10:22] = .1
    state[:, 22:34] = .5
    state[4, 1:4] = torch.tensor([.25, 0, -.968246])
    scan = torch.zeros(9, 273)
    scan[5, 150] = .08
    command = torch.tensor([[.3,0,0],[0,.1,0],[0,0,.2],[.3,.025,.05],[.3,0,0],
                            [.1,0,0],[.3,0,0],[0,0,0],[0,0,0.]])
    terrain = torch.tensor([0,0,0,0,TERRAIN_TYPES.index("slope"),TERRAIN_TYPES.index("up"),0,0,0])
    contacts = torch.tensor([1.,1.,1.,1.,1.,.5,0.,1.,0.])
    leg, lift = scales(state[:, 1:4], contacts, command, scan, terrain, precision)
    assert leg[0] == 1 and leg[1] < 1 and leg[2] < 1 and leg[3] > leg[1]
    assert leg[5] < 1 and leg[6] < 1 and lift[6] == 1
    assert leg[7] == leg[8] == lift[7] == lift[8] == 1
    default = torch.tensor([-.1,.9,-1.8,.1,.9,-1.8,-.1,.9,-1.8,.1,.9,-1.8])
    constants = dict(kp=torch.ones(12)*20, kd=torch.ones(12), effort=torch.ones(12)*45,
                     default_q=default, limits=torch.tensor([[-3.,3.]]).expand(12,2),
                     terrain_posture_v2=True, rolling_rewards=True, precision_optimization=precision,
                     rolling_gate_settings=precision["rolling_gate"])
    a = torch.zeros(9,16)
    imagined = reward_terms(state,a,a,command,constants,torch.ones(9),scan=scan,
                            contact_fraction=contacts,terrain_type=terrain)
    real = rolling_costs(state,command,scan,default,precision["rolling_gate"],precision,terrain,contacts)
    real["leg_posture"] = posture_cost(state[:,10:22],scan,command,terrain,precision,state[:,1:4],contacts)
    for k,v in real.items():
        torch.testing.assert_close(v, imagined[k], atol=1e-7,rtol=0.)
    return dict(names=["straight","lateral","yaw","mixed","slope","stairs","no_support","stop","stop_no_support"],
                leg_scale=leg.tolist(), lift_scale=lift.tolist(), costs={k:v.tolist() for k,v in real.items()},
                identical_endpoint_reward_math=True)


def physical_reward_noise_validation(args, config, precision):
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from go2w_supermimic.core.terrain_posture import env_posture_cost, posture_cost
    from go2w_supermimic.core.rolling_rewards import env_rolling_cost, rolling_costs
    from go2w_supermimic.core.adaptive_leg_motion import contact_fraction
    from go2w_supermimic.core.motion_estimator import latest_frame
    from go2w_supermimic.core.policy import frame
    from evaluate import configure, FixedCommand
    from mjlab.envs import ManagerBasedRlEnv

    checkpoint = torch.load(args.physical, map_location="cpu", weights_only=True)
    precision = {**precision, "adaptive_leg_motion": config["adaptive_leg_motion"]}
    control = FixedCommand()
    control.value = (.1, .05, .1)
    cfg = configure(checkpoint, "flat", 0, control, .25)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=2026)
        bridge = TerrainBridge(env, TerrainField.from_env(env))
        env._go2w_posture_bridge = bridge
        noise_errors = []
        for _ in range(10):
            obs, _, _, _, _ = env.step(torch.zeros(2,16))
            state = bridge.state()
            wheel = latest_frame(obs["actor"])[:, 30:34]
            noise_errors.append((wheel-state[:,34:38]*.05).abs().max().item())
        assert 0 < max(noise_errors) <= .012501
        env._precision_optimization_config = precision
        contact = contact_fraction(env)
        pose = bridge.pose()
        scan = bridge.field.scan(state,pose)
        command = env.command_manager.get_command("twist")
        terrain = env.scene.terrain.terrain_types
        default = bridge.robot.data.default_joint_pos[0,bridge.legs]
        real = {name:env_rolling_cost(env,name) for name in ("rolling_leg_motion","unnecessary_wheel_lift")}
        direct = rolling_costs(state,command,scan,default,precision["rolling_gate"],precision,terrain,contact)
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        real["leg_posture"] = env_posture_cost(env, SceneEntityCfg("robot", joint_ids=bridge.legs))
        direct["leg_posture"] = posture_cost(state[:,10:22],scan,command,terrain,precision,state[:,1:4],contact)
        maximum = max(float((real[k]-direct[k]).abs().max()) for k in real)
        assert maximum <= 1e-6
        raw = state.clone()
        draws = tuple(torch.full((2,k),.75) for k in (3,3,12,12,4))
        noisy = frame(raw,torch.zeros(2,16),command,torch.zeros(2,12),noise=True,
                      noise_draws=draws,actor_wheel_vel=True,wheel_velocity_noise_amplitude=.25)
        torch.testing.assert_close(noisy[:,30:34],(state[:,34:38]+.125)*.05)
        torch.testing.assert_close(raw,state)
        return {"real_mjlab_wheel_noise_max_scaled":max(noise_errors),
                "real_reward_wrapper_max_difference":maximum,"physical_state_unchanged":True}
    finally:
        env.close()


def compiled_validation(args, config, precision):
    from go2w_supermimic.core.train import Learner, parser
    from go2w_supermimic.core.terrain import TerrainField
    from go2w_supermimic.core.policy import frame, actor_terms
    from go2w_supermimic.core.motion_estimator import MotionReplay, horizontal_velocity
    from go2w_supermimic.core.replay import Replay
    from go2w_supermimic.core.imagine import make_imagined_step, rollout, frozen, lambda_returns
    from go2w_supermimic.core.training_acceleration import compile_kernel, fixed_wm_step, critic_loss
    from go2w_supermimic.core.training_accumulation import observation_noise
    from validate_execution_modes import validate_compiled_kernels

    device = args.device
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    initial = torch.load(args.wm_initial, map_location=device, weights_only=True)
    captured = torch.load(args.wm_batch, map_location=device, weights_only=True)["batch"]
    field = TerrainField(*initial["field"])
    cli = parser().parse_args(["--device",device,"--terrain","--terrain-revision","8",
                              "--motion-estimation-config",str(TOOL_DIR/"motion_estimation_config.json"),
                              "--precision-optimization-config",str(TOOL_DIR/"precision_optimization_config.json"),
                              "--actor-observe-wheel-velocity","--actor-hidden","512","256","128",
                              "--imag-micro-batch","4","--horizon","32","--execution","queued"])
    cli.wm_execution = "fixed_shape_eager"
    learner = Learner(cli, field)
    learner.model.load_state_dict(learner.model_class.from_checkpoint(checkpoint["world_model"]).state_dict())
    learner.actor.load_state_dict(checkpoint["actor"])
    learner.estimator.load_state_dict(checkpoint["motion_estimator_state_dict"])
    learner.critic.load_state_dict(checkpoint["critic"])
    learner.target.load_state_dict(checkpoint["target_critic"])
    learner.precision_config["adaptive_leg_motion"] = config["adaptive_leg_motion"]
    precision = learner.precision_config
    if config.get("wheel_axial_slip", {}).get("enabled", False):
        precision["wheel_axial_slip"] = config["wheel_axial_slip"]
    report = {}
    batch = {k:v[:4] for k,v in captured.items()}
    for name, fn in (("eager", fixed_wm_step),("compiled",compile_kernel(fixed_wm_step,preserve_eager_rounding=True))):
        learner.model._fixed_wm_step = fn
        learner.model.zero_grad(set_to_none=True)
        if device.startswith("cuda"):torch.cuda.synchronize()
        start = time.monotonic()
        loss = learner.model.terrain_loss(batch,field)
        loss.backward()
        if device.startswith("cuda"):torch.cuda.synchronize()
        grad = flatten([p.grad for p in learner.model.parameters() if p.grad is not None])
        assert torch.isfinite(grad).all()
        if name=="eager":
            baseline=(float(loss),grad)
        else:
            report["wm"] = dict(loss_abs=abs(float(loss)-baseline[0]),gradient=compare(baseline[1],grad),
                                first_call_s=time.monotonic()-start)
    state, previous, context, pose = (batch[k][:,0] for k in ("state","previous","context","world_pose"))
    command = state.new_tensor([[.3,0,0],[0,.1,0],[0,0,.2],[.2,.02,.1]])
    bias = state.new_zeros(4,12)
    order = checkpoint["env_action_order"]
    latest = frame(state,previous[:,order],command,bias,actor_wheel_vel=True)
    history = torch.cat([v.repeat(1,5) for v in latest.split([w for _,w in actor_terms(True)],dim=-1)],-1)
    with torch.no_grad():
        rec = learner.estimator.initial(latest)
        for _ in range(60):
            rec,_,_=learner.estimator(latest,rec,torch.zeros(4,device=device))
    course = state.new_zeros(4,5)
    course[:,0]=state.new_tensor([0,0,0,1])
    seed=dict(state=state,previous=previous,context=context,world_pose=pose,command=command,
              history=history,bias=bias,recurrent=rec,motion_error=state.new_zeros(4,3),course=course)
    default=state.new_tensor([-.1,.9,-1.8,.1,.9,-1.8,-.1,.9,-1.8,.1,.9,-1.8])
    constants=dict(kp=state.new_tensor([20,20,40]*4),kd=state.new_tensor([1,1,2]*4),
                   effort=state.new_tensor([23.5,23.5,45]*4),default_q=default,
                   limits=state.new_tensor([[-3.,3.]]).expand(12,2),leg_action_scale=state.new_tensor([.25,.6,.8]*4),
                   wheel_action_scale=35.,terrain_rewards=True,terrain_posture_v2=True,rolling_rewards=True,
                   obstacle_progress=True,nonwheel_collision=True,precision_optimization=precision,
                   rolling_gate_settings=precision["rolling_gate"])
    weights=dict(track_linear_velocity=1.,track_angular_velocity=1.,upright=.5,leg_posture=-.4,
                 standstill=-2.,action_rate_l2=-.01,joint_torques_l2=-.0001,dof_pos_limits=-.1,
                 terminated=-1.,unnecessary_wheel_lift=-.2,rolling_leg_motion=-.12,obstacle_progress=.5,
                 wheel_velocity_tracking=.1,accumulated_motion_tracking=-.3)
    if precision.get("wheel_axial_slip", {}).get("enabled", False):
        weights["wheel_axial_slip"] = precision["wheel_axial_slip"]["weight"]
    noise=observation_noise(state,32,True)
    eager=make_imagined_step(learner.model,learner.actor,constants,weights,order,field=field,estimator=learner.estimator)
    compiled=compile_kernel(eager,preserve_eager_rounding=True)
    estimator_before = flatten(learner.estimator.parameters())
    with frozen(learner.model,learner.target,learner.estimator):
        scan,ground=field.scan_with_base(state,pose)
        step_args=(state,previous,history,pose,scan,ground,command,context,bias,seed["motion_error"],course)
        a=eager(*step_args,noise_draws=tuple(v[0] for v in noise),recurrent=rec)
        b=compiled(*step_args,noise_draws=tuple(v[0] for v in noise),recurrent=rec)
        report["step"]={"recurrent":compare(a[-1].detach().cpu(),b[-1].detach().cpu()),
                        "reward":compare(a[6].detach().cpu(),b[6].detach().cpu())}
        results=[]
        for fn in (eager,compiled):
            if device.startswith("cuda"):torch.cuda.synchronize()
            start=time.monotonic()
            loss,x,y=rollout(learner.model,learner.actor,learner.target,seed,constants,weights,order,horizon=32,
                              field=field,estimator=learner.estimator,step_fn=fn,noise_draws=noise)
            gradients=torch.autograd.grad(loss,tuple(learner.actor.parameters()))
            if device.startswith("cuda"):torch.cuda.synchronize()
            results.append((float(loss),flatten(gradients),x.detach(),y.detach(),time.monotonic()-start))
        left,right=results
        report["h32"]={"loss_abs":abs(left[0]-right[0]),"gradient":compare(left[1],right[1]),
                       "critic_targets":compare(left[3].cpu(),right[3].cpu()),"seconds":[left[4],right[4]]}
        micro_grad = []
        for i in range(4):
            part = slice(i, i+1)
            loss, _, _ = rollout(learner.model,learner.actor,learner.target,
                 {k:v[part] for k,v in seed.items()},constants,weights,order,horizon=32,
                 field=field,estimator=learner.estimator,step_fn=eager,
                 noise_draws=tuple(v[:,part] for v in noise))
            micro_grad.append(flatten(torch.autograd.grad(loss/4,tuple(learner.actor.parameters()))))
        report["microbatch"] = compare(left[1],torch.stack(micro_grad).sum(0))
        learner.optimizers[1].zero_grad(set_to_none=True)
        loss,_,_=rollout(learner.model,learner.actor,learner.target,seed,constants,weights,order,
                        horizon=32,field=field,estimator=learner.estimator,step_fn=compiled,noise_draws=noise)
        loss.backward()
        learner.optimizers[1].step()
    assert torch.equal(estimator_before,flatten(learner.estimator.parameters()))
    actor_before=flatten(learner.actor.parameters())
    side=Replay(8,4,device)
    motion=MotionReplay(side,{**config,"burn_in":3,"sequence_length":5,"batch":4})
    recurrent=learner.estimator.initial(latest)
    with torch.no_grad():
        for t in range(8):
            reset=torch.full((4,),t==0,device=device,dtype=torch.bool)
            physical=batch["state"][:,t]
            obs=frame(physical,batch["previous"][:,t,order],command,bias,actor_wheel_vel=True)
            motion.add(obs,horizontal_velocity(physical),batch["pose"][:,t],state.new_zeros(4,3),
                       torch.zeros(4,device=device,dtype=torch.long),reset,recurrent,0)
            recurrent,_,_=learner.estimator(obs,recurrent,reset)
            side.add(**{k:torch.zeros_like(v[0]) for k,v in side.data.items()})
    est_results=[]
    for step_fn in (learner.estimator,learner.estimator_step):
        torch.manual_seed(2026)
        terms=motion.loss(learner.estimator,step_fn)
        gradients=torch.autograd.grad(terms.sum(),tuple(learner.estimator.parameters()))
        est_results.append((terms.detach().cpu(),flatten(gradients)))
    report["estimator"]={"loss":compare(est_results[0][0],est_results[1][0]),
                         "gradient":compare(est_results[0][1],est_results[1][1])}
    learner.optimizers[0].zero_grad(set_to_none=True)
    learner.estimator_optimizer.zero_grad(set_to_none=True)
    motion.loss(learner.estimator,learner.estimator_step).sum().backward()
    learner.estimator_optimizer.step()
    assert torch.equal(actor_before,flatten(learner.actor.parameters()))
    report["optimizer_isolation"]={"actor_update_keeps_estimator":True,"estimator_update_keeps_actor":True}
    # Independent Critic and lambda-return checks with identical tensors.
    inputs=left[2].flatten(0,1)
    targets=left[3].flatten()
    ids=torch.arange(len(inputs),device=device)
    ref=run_critic(learner.critic,learner.optimizers[2].state_dict(),inputs,targets,ids,critic_loss)
    opt=run_critic(learner.critic,learner.optimizers[2].state_dict(),inputs,targets,ids,compile_kernel(critic_loss))
    report["critic"]={"loss_abs":abs(ref["loss"]-opt["loss"]),"gradient":compare(ref["gradient"],opt["gradient"]),
                      "optimizer_delta":compare(ref["optimizer_delta"],opt["optimizer_delta"])}
    samples=[torch.rand(32,4,device=device,requires_grad=True) for _ in range(3)]
    results=[]
    for func in (lambda_returns,compile_kernel(lambda_returns)):
        value=func(*samples,.99,.95)
        grads=torch.autograd.grad(value.sum(),samples)
        results.append((value.detach().cpu(),flatten(grads)))
    report["lambda_returns"]={"value":compare(results[0][0],results[1][0]),"gradient":compare(results[0][1],results[1][1])}
    for name in ("wm", "h32", "critic"):
        assert report[name]["loss_abs"] < 2e-4
        assert report[name]["gradient"]["relative_l2"] < 2e-3
    assert report["microbatch"]["relative_l2"] < 2e-3
    assert report["estimator"]["gradient"]["relative_l2"] < 2e-3
    assert report["step"]["recurrent"]["relative_l2"] < 2e-3
    assert report["lambda_returns"]["gradient"]["relative_l2"] < 2e-3
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--legacy",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--physical",type=Path)
    p.add_argument("--wm-initial",type=Path)
    p.add_argument("--wm-batch",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    config=json.loads((TOOL_DIR/"motion_estimation_config.json").read_text())
    precision=TOOL_DIR/"precision_optimization_config.json"
    with aligned_source(args.reference,accelerated=True,optimization_config=precision,
                        motion_estimation_config=TOOL_DIR/"motion_estimation_config.json") as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        from go2w_supermimic.core.precision_optimization import load_config
        report={"adaptive_rewards":reward_validation(config,load_config(str(precision)))}
        if args.legacy:
            report["anchor"]=anchor_validation(args,config)
        if args.physical:
            report["physical_reward_noise"] = physical_reward_noise_validation(args,config,load_config(str(precision)))
        if args.checkpoint:
            report["compiled"]=compiled_validation(args,config,load_config(str(precision)))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
