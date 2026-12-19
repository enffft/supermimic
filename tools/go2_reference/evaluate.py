"""Deterministic physical Go2 Blind Actor evaluation and trace export."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from go2w_supermimic.core.policy import load_actor,frame,push_history,actor_terms
from go2w_supermimic.core.precision_optimization import load_config
from go2w_supermimic.core.terrain import TerrainField
from go2w_supermimic.core.stair_curriculum import KINDS,level_limits,stair_pass
from go2_task import make_cfg,Go2Bridge,DT


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--terrain',choices=KINDS,default='flat')
    p.add_argument('--level',type=int,default=0)
    p.add_argument('--command',nargs=3,type=float,default=[.3,0.,0.])
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.seconds<DT:
        p.error('Duration must contain at least one control step')
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    actor=load_actor(ckpt,args.device)
    config=load_config(Path(__file__).with_name('precision_config.json'))
    options=SimpleNamespace(num_envs=1,history=actor.history,seed=0)
    cfg=make_cfg(options,config,play=True)
    cfg.seed=args.seed
    cfg.episode_length_s=max(35.,args.seconds+1.)
    env=ManagerBasedRlEnv(cfg=cfg,device=args.device)
    try:
        env._precision_optimization_config=config
        terrain=env.scene.terrain
        kind=KINDS.index(args.terrain)
        if not 0<=args.level<=level_limits(env)[kind]:
            raise ValueError('Terrain level outside Go2 course')
        terrain.terrain_types.fill_(kind);terrain.terrain_levels.fill_(args.level)
        terrain.env_origins.copy_(terrain.terrain_origins[args.level,kind])
        env.reset(seed=args.seed)
        field=TerrainField.from_env(env)
        bridge=Go2Bridge(env,field)
        term=env.command_manager.get_term('twist')
        command=torch.tensor([args.command],device=args.device)
        term.vel_command_b.copy_(command)
        term.time_left.fill_(args.seconds+10.)
        term.is_standing_env.fill_(command.abs().max()==0)
        term.is_heading_env.fill_(False);term.is_world_env.fill_(False)
        previous=torch.zeros(1,12,device=args.device)
        bias=bridge.robot.data.encoder_bias[:,bridge.legs]
        latest=frame(bridge.state(),previous,command,bias)
        history=torch.cat([v.repeat(1,actor.history) for v in latest.split([w for _,w in actor_terms(False)],-1)],-1)
        start=bridge.pose().clone()
        records=[]
        crossing=None
        reason='completed'
        for step in range(round(args.seconds/DT)):
            action=actor(history)
            _,_,terminated,truncated,_=env.step(action)
            state,pose,contacts=bridge.state(),bridge.pose(),bridge.contacts()
            centers,_=field.feet(state,pose)
            clearance=centers[:,:,2]-.022-field.sample(centers[...,:2])
            actual=torch.cat((state[:,4:6],state[:,9:10]),-1)
            records.append(torch.cat((pose,actual,clearance,contacts[:,:4]),-1)[0].cpu().numpy())
            if not torch.isfinite(state).all():
                reason='nonfinite';break
            if terminated.item() or truncated.item():
                reason='terminated' if terminated.item() else 'truncated';break
            if args.terrain in ('up','down') and crossing is None:
                offset=bridge.robot.data.root_link_pos_w-terrain.env_origins
                passed=stair_pass(offset,state[:,1:4],terrain.terrain_levels,terrain.terrain_types==1)&(contacts[:,:4].sum(-1)>=2)
                if passed.item(): crossing=(step+1)*DT
            history=push_history(history,frame(state,action,command,bias),actor.history)
        trace=np.asarray(records)
        window=trace[-min(len(trace),250):,3:6]
        result=dict(checkpoint=str(args.checkpoint.resolve()),sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    command=args.command,terrain=args.terrain,level=args.level,seed=args.seed,terrain_seed=0,
                    duration_s=len(trace)*DT,status=reason,steady_mean_velocity=window.mean(0).tolist(),
                    steady_rmse=np.sqrt(((window-np.array(args.command))**2).mean(0)).tolist(),
                    pose_change=(bridge.pose()-start)[0].tolist(),stair_landing_time_s=crossing)
        args.output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(args.output/'trace.npz',trace=trace,time=np.arange(1,len(trace)+1)*DT,
                            columns=['x','y','yaw','vx','vy','wz','FL_clearance','FR_clearance','RL_clearance','RR_clearance','FL_contact','FR_contact','RL_contact','RR_contact'])
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
    finally: env.close()


if __name__=='__main__':
    main()
