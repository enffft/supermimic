"""Go2 Blind V8 structured-WM online learning on real MJLab/MuJoCo Warp steps."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from go2w_supermimic.core.bridge import pose_delta
from go2w_supermimic.core.train import Learner, parser, actor_learning_rate
from go2w_supermimic.core.policy import actor_observation_schema
from go2w_supermimic.core.replay import Replay
from go2w_supermimic.core.imagine import reward_terms
from go2w_supermimic.core.go2_gait import gait_terms
from go2w_supermimic.core.obstacle_rewards import obstacle_gate
from go2w_supermimic.core.precision_optimization import (load_config,reset_motion_error_for_command,
                                                         update_real_motion_error)
from go2w_supermimic.core.stair_curriculum import buffers, stair_pass, summary
from go2w_supermimic.core.terrain import TerrainField
from go2w_supermimic.core.training_acceleration import set_precision, ordered_physics
from go2w_supermimic.core.training_accumulation import restore_rng
from go2_task import Go2Bridge, make_cfg, DT, DECIMATION

ROOT=Path(__file__).resolve().parent


def arguments():
    p=parser()
    p.add_argument('--config',default=str(ROOT/'train_config.json'))
    p.add_argument('--run-seconds',type=float,default=27000.)
    p.add_argument('--save-seconds',type=float,default=2700.)
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config',default=str(ROOT/'train_config.json'))
    pre_args,_=pre.parse_known_args()
    p.set_defaults(**json.loads(Path(pre_args.config).read_text()))
    p.set_defaults(precision_optimization_config=str(ROOT/'precision_config.json'))
    args=p.parse_args()
    if not args.output or args.init_actor or args.teacher_task or args.actor_observe_wheel_velocity:
        p.error('Go2 experiment uses the 225D Blind schema and a new output directory')
    if args.warmup<0 or args.wm_window>args.buffer_len or not args.imag_micro_batch:
        p.error('Invalid WM warmup or batch configuration')
    if args.run_seconds<=0 or args.save_seconds<=0:
        p.error('Time budgets must be positive')
    args.physics_decimation=DECIMATION
    args.control_dt=DT
    return args


class Runner:
    def __init__(self,args,env,precision,output):
        self.args,self.env,self.precision,self.output=args,env,precision,output
        env._precision_optimization_config=precision
        self.obs,_=env.reset(seed=args.seed)
        self.field=TerrainField.from_env(env)
        self.bridge=Go2Bridge(env,self.field)
        self.learner=Learner(args,self.field)
        assert self.obs['actor'].shape==(args.num_envs,225)
        assert self.learner.actor.net[0].in_features==225
        assert self.learner.actor.net[-1].out_features==12
        assert self.bridge.state().shape==(args.num_envs,34)
        self.replay=Replay(args.buffer_len,args.num_envs,args.device,history_dim=225,terrain=True,
                           contacts=True,courses=True,collisions=True,motion_error=True)
        self.previous=torch.zeros(args.num_envs,12,device=args.device)
        self.ou=torch.zeros_like(self.previous)
        self.error=torch.zeros(args.num_envs,3,device=args.device)
        self.last_command=torch.zeros_like(self.error)
        self.weights=precision['reward_weights']
        buffers(env)
        self.terrain_stats=env._stair_stats
        self.start=0
        if args.resume:
            self.start=self.learner.load(args.resume,list(range(12)),DT)
            if self.start>=args.iterations:
                raise ValueError('iterations must exceed resumed checkpoint step')
            saved=self.learner.terrain_state
            terrain=env.scene.terrain
            if saved['levels'].shape!=terrain.terrain_levels.shape:
                raise ValueError('Go2 resume requires matching environment count')
            terrain.terrain_levels.copy_(saved['levels'])
            terrain.terrain_types.copy_(saved['types'])
            terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels,terrain.terrain_types])
            self.terrain_stats.copy_(self.learner.curriculum_state['stats'])
            restore_rng(self.learner.rng_state,args.device)
            self.obs,_=env.reset()
        # Verify analytic foot FK against the compiled Go2 foot centers.
        ids,_=self.bridge.robot.find_sites(('FL','FR','RL','RR'),preserve_order=True)
        center,_=self.field.feet(self.bridge.state(),self.bridge.pose())
        fk_error=float((center-self.bridge.robot.data.site_pos_w[:,ids]).abs().max())
        if fk_error>2e-4:
            raise RuntimeError(f'Go2 FK disagrees with physical foot sites: {fk_error}')
        (output/'contracts.json').write_text(json.dumps(dict(actor_input=225,action_dim=12,
            state_dim=34,context_dim=7,terrain_features=281,foot_fk_max_error_m=fk_error,
            observation_schema=actor_observation_schema(args.history,False),
            action_names=list(self.bridge.robot.find_joints(
                tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf')),
                preserve_order=True)[1])),indent=2)+'\n')
        print('Go2 FK maximum error',fk_error,'Replay MiB',sum(t.numel()*t.element_size() for t in self.replay.data.values())/2**20,flush=True)

    @torch.no_grad()
    def collect(self):
        args,env,learner,bridge,field=self.args,self.env,self.learner,self.bridge,self.field
        terrain=env.scene.terrain
        state,pose,context=bridge.state(),bridge.pose(),bridge.context()
        history=self.obs['actor'].clone()
        command=env.command_manager.get_command('twist').clone()
        types,levels,origins=terrain.terrain_types.clone(),terrain.terrain_levels.clone(),terrain.env_origins.clone()
        traversal=env._precision_longitudinal_task.clone()
        self.error=reset_motion_error_for_command(self.error,command,self.last_command,self.precision)
        self.last_command.copy_(command)
        start_error=self.error.clone()
        bias=bridge.robot.data.encoder_bias[:,bridge.legs].clone()
        learner.actor.norm.update(history)
        learner.critic.norm.update(learner.critic_input(state,command,context,self.previous,pose,start_error))
        learner.target.norm.load_state_dict(learner.critic.norm.state_dict())
        explore=self.precision['exploration']
        rho=explore['ou_rho']
        self.ou=rho*self.ou+math.sqrt(1-rho*rho)*torch.randn_like(self.ou)
        scales=self.ou.new_tensor([explore['hip_noise'],explore['thigh_noise'],explore['calf_noise']]*4)
        action=(learner.actor(history)+scales*self.ou).clamp(-1.,1.)
        obs,_,terminated,truncated,_=env.step(action[:,bridge.to_env])
        terminated,truncated=terminated.clone(),truncated.clone()
        nxt,new_pose,contacts=bridge.state(),bridge.pose(),bridge.contacts()
        delta=pose_delta(pose,new_pose)
        bad=~(torch.isfinite(nxt).all(-1)&torch.isfinite(new_pose).all(-1)&
              torch.isfinite(contacts).all(-1)&torch.isfinite(obs['actor']).all(-1))
        valid=~(terminated|truncated|bad)
        scan=field.scan(nxt,new_pose)
        self.error,motion_loss=update_real_motion_error(start_error,pose,new_pose,command,DT,self.precision,types)
        terms=reward_terms(nxt,action,self.previous,command,bridge.constants,(~terminated).float(),
                           scan,terrain_type=types,traversal_marker=traversal)
        terms.update(gait_terms(nxt,new_pose,command,field,contacts[:,:4],types,self.precision['gait']))
        terms['accumulated_motion_tracking']=motion_loss
        terms['joint_torques_l2']=bridge.robot.data.actuator_force.square().sum(-1)
        weighted={k:DT*self.weights[k]*v for k,v in terms.items()}
        reward=sum(weighted.values())
        bad|=~torch.isfinite(reward)
        valid&=~bad
        centers,_=field.feet(nxt,new_pose)
        foot_ground=field.sample(centers[...,:2])
        platform_height=foot_ground.new_tensor(self.precision['course']['platform_heights_m'])[levels]
        env._platform_seen_top|=((types==3)&(contacts[:,:4].sum(-1)>=2)&
                          (foot_ground>=origins[:,2:3]+platform_height[:,None]-.01).all(-1)&
                          (bridge.robot.data.root_link_pos_w[:,2]>=origins[:,2]+platform_height+.18))
        speed=command[:,0].abs()
        longitudinal=(speed>.05)&(command[:,1].abs()<=.05)&(command[:,2].abs()<=.1)
        longitudinal=torch.where((types>=1)&(types<=3),traversal,longitudinal)
        stalled=longitudinal&(nxt[:,4]*command[:,0].sign()<torch.maximum(speed*.2,speed.new_full((),.01)))&(obstacle_gate(scan)>.5)
        env._stair_stall_time=torch.where(stalled,env._stair_stall_time+DT,0.)
        env._stair_stuck|=env._stair_stall_time>=3.
        ground=field.sample(pose[:,:2])
        rise=field.sample(new_pose[:,:2])-ground
        forward=(delta[:,:2]*command[:,:2]).sum(-1)>0
        reached=stair_pass(bridge.robot.data.root_link_pos_w-origins,nxt[:,1:4],levels,types==1)
        crossing=(pose[:,0]-origins[:,0]).abs()<=2.8
        course=torch.stack((types.float(),levels.float(),((rise>.005)&forward&valid).float(),
                            (reached&crossing&valid).float(),traversal.float()),-1)
        collision=torch.stack((env._nonwheel_light,env._nonwheel_severe),-1).float()
        label_valid=env._nonwheel_label_valid&~bad&torch.isfinite(state).all(-1)
        self.replay.add(state=state,action=action,previous=self.previous,context=context,
            next=torch.nan_to_num(nxt),pose=torch.nan_to_num(delta),valid=valid[:,None],
            history=history,command=command,bias=bias,world_pose=pose,motion_error=start_error,
            next_contacts=torch.nan_to_num(contacts),course=course,collision=collision,
            collision_valid=label_valid[:,None])
        if valid.any():
            model_context=torch.cat((context,field.features(state,pose,ground)),-1)
            learner.model.update_stats(state[valid],action[valid],self.previous[valid],model_context[valid],
                nxt[valid],delta[valid],pose[valid],field,dt=DT,ground_base=ground[valid])
        ended=~valid
        self.obs=obs
        if ended.any():
            self.obs,_=env.reset(env_ids=ended.nonzero(as_tuple=True)[0])
        self.previous=action.masked_fill(ended[:,None],0.)
        self.ou[ended]=0.
        self.error[ended]=0.
        self.last_command[ended]=0.
        if not torch.isfinite(self.obs['actor']).all():
            raise RuntimeError('Go2 reset did not restore finite observations')
        learner.env_steps+=1
        measured=torch.cat((nxt[:,4:6],nxt[:,9:10]),-1)
        velocity_mae=torch.where(valid[:,None],(measured-command).abs(),0.).sum(0)/valid.sum().clamp_min(1)
        foot_clearance=centers[:,:,2]-.022-foot_ground
        swing=(contacts[:,:4]<.5)&valid[:,None]
        moving=(command.abs().amax(-1)>1e-6)&valid
        swing&=moving[:,None]
        return dict(reward=float(torch.where(bad,0.,reward).mean()),valid=int(valid.sum()),invalid=int(bad.sum()),
                    terminated=int(terminated.sum()),truncated=int(truncated.sum()),
                    velocity_mae=velocity_mae.tolist(),swing_clearance_m=float(torch.where(swing,foot_clearance,0.).sum()/swing.sum().clamp_min(1)),
                    swing_samples=int(swing.sum()),reward_terms={k:float(torch.where(bad,0.,v).mean()) for k,v in weighted.items()})

    def save(self,step):
        learner,terrain=self.learner,self.env.scene.terrain
        learner.terrain_state=dict(levels=terrain.terrain_levels.clone(),types=terrain.terrain_types.clone())
        learner.curriculum_state=dict(stats=self.env._stair_stats.clone(),stage=self.precision['commands']['stage'])
        path=self.output/f'model_{step}.pt'
        learner.save(path,step,list(range(12)),DT)

    def run(self):
        args,learner,replay=self.args,self.learner,self.replay
        began=time.monotonic()
        last_save=0.
        terminate=False
        def stop(signum,frame):
            nonlocal terminate
            terminate=True
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        reject=0
        wm_reject=0
        with (self.output/'metrics.jsonl').open('w') as log:
            for step in range(self.start,args.iterations):
                actor_age=learner.optimizer_steps['actor']
                learner.optimizers[1].param_groups[0]['lr']=actor_learning_rate(args,actor_age)
                physical=self.collect()
                wm_loss=actor_loss=critic_loss=None
                phase='wm_warmup' if step-self.start<args.warmup else 'joint'
                if replay.size>=args.wm_window:
                    for _ in range(args.wm_updates):
                        batch=replay.sample_world_model(args.wm_batch,args.wm_window,capacity=args.archive_size)
                        wm_loss=learner.fit(batch)
                    wm_reject=wm_reject+1 if wm_loss is None else 0
                    if wm_reject>=3:
                        raise RuntimeError('Three consecutive World Model optimizer failures')
                    if phase=='joint':
                        seed,_=replay.sample_actor(args.imag_batch,self.precision['adaptive_sampling'],learner.adaptive_sampler)
                        old=learner.optimizer_steps['actor']
                        actor_loss,critic_loss=learner.improve(seed,self.bridge.constants,self.weights,list(range(12)),DT)
                        reject=0 if learner.optimizer_steps['actor']>old else reject+1
                        if reject>=3:
                            raise RuntimeError('Three consecutive Actor optimizer failures')
                    settings=self.precision['adaptive_sampling']
                    if (step+1)%settings['update_interval_iterations']==0:
                        probe=replay.sample(max(4096,10*settings['min_valid_samples']),2,('state','command','valid','course'))
                        stable=probe['valid'][:,:,0].bool().all(-1)&((probe['command'][:,0]-probe['command'][:,1]).abs().amax(-1)<1e-6)
                        learner.adaptive_sampler.update(probe['command'][:,1],probe['state'][:,1],probe['course'][:,1],
                            probe['valid'][:,1,0].bool(),settings,self.env._stair_stats,stable=stable)
                elapsed=time.monotonic()-began
                final=terminate or elapsed>=args.run_seconds or step+1==args.iterations
                # Save before publishing completion so a final status always
                # corresponds to a durable checkpoint.
                if elapsed-last_save>=args.save_seconds or final:
                    self.save(step+1)
                    last_save=elapsed
                if step==self.start or step==self.start+args.warmup or (step+1)%args.log_interval==0 or final:
                    def scalar(x): return None if x is None else float(x)
                    grad=learner.actor.net[0].weight.grad
                    row=dict(step=step+1,phase=phase,elapsed_s=elapsed,optimizer_steps=learner.optimizer_steps,
                             skipped_updates=learner.skipped_updates,wm_loss=scalar(wm_loss),
                             actor_loss=scalar(actor_loss),critic_loss=scalar(critic_loss),
                             actor_gradient=None if grad is None else float(grad.norm()),
                             actor_lr=learner.optimizers[1].param_groups[0]['lr'],
                             peak_allocated_mib=torch.cuda.max_memory_allocated(args.device)/2**20,
                             **physical)
                    print(json.dumps(row,allow_nan=False),flush=True)
                    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                    status=dict(**row,finished=final,budget_s=args.run_seconds,
                               updated_utc=datetime.now(timezone.utc).isoformat())
                    temp=self.output/'status.json.tmp'
                    temp.write_text(json.dumps(status,indent=2,allow_nan=False)+'\n')
                    temp.replace(self.output/'status.json')
                if final:
                    break
        (self.output/'terrain_summary.json').write_text(json.dumps(summary(self.env),indent=2)+'\n')


def main():
    args=arguments()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    set_precision(args.precision,args.device)
    precision=load_config(args.precision_optimization_config)
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    (output/'precision_config.json').write_text(json.dumps(precision,indent=2)+'\n')
    with ordered_physics(args.execution,args.device):
        env=ManagerBasedRlEnv(cfg=make_cfg(args,precision),device=args.device)
        try:
            Runner(args,env,precision,output).run()
        finally:
            env.close()


if __name__=='__main__':
    main()
