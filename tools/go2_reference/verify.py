"""Physical observation/history, reset and gait gradient checks."""
import json
from pathlib import Path
import sys
import torch
from mjlab.envs import ManagerBasedRlEnv
from go2w_supermimic.core.policy import frame,push_history,actor_terms
from go2w_supermimic.core.precision_optimization import mirror_action,mirror_observation,load_config
from go2w_supermimic.core.go2_gait import gait_terms
from go2w_supermimic.core.training_acceleration import ordered_physics
from go2_task import make_cfg
from train import Runner,arguments


def main():
    args=arguments()
    precision=load_config(args.precision_optimization_config)
    p=Path(args.output);p.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    with ordered_physics(args.execution,args.device):
        env=ManagerBasedRlEnv(cfg=make_cfg(args,precision,play=True),device=args.device)
        try:
            runner=Runner(args,env,precision,p)
            b=runner.bridge
            h=runner.obs['actor'].clone()
            cmd=env.command_manager.get_command('twist').clone()
            state=b.state();pose=b.pose()
            latest=frame(state,runner.previous,cmd,b.robot.data.encoder_bias[:,b.legs])
            repeated=torch.cat([x.repeat(1,args.history) for x in latest.split([w for _,w in actor_terms(False)],-1)],-1)
            torch.testing.assert_close(h,repeated,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(mirror_observation(mirror_observation(h)),h)
            x=torch.randn(args.num_envs,12,device=args.device)
            torch.testing.assert_close(mirror_action(mirror_action(x)),x)
            s=state.detach().clone().requires_grad_()
            prob=torch.full((len(s),4),.5,device=args.device,requires_grad=True)
            terms=gait_terms(s,pose,torch.tensor([0.,.15,0.],device=args.device).expand(len(s),-1),
                              runner.field,prob,env.scene.terrain.terrain_types,precision['gait'])
            loss=sum(precision['reward_weights'][k]*v.mean() for k,v in terms.items())
            grads=torch.autograd.grad(loss,(s,prob))
            assert all(torch.isfinite(g).all() for g in grads) and grads[0][:,10:22].norm()>0
            # Force one timeout. Other worlds must advance exactly one history frame.
            env.episode_length_buf[0]=100000
            result=runner.collect()
            assert runner.replay.data['valid'][0,0,0]==0 and env.episode_length_buf[0]==0
            assert runner.previous[0].abs().sum()==0
            latest=frame(b.state(),runner.previous,env.command_manager.get_command('twist'),
                         b.robot.data.encoder_bias[:,b.legs])
            expected=push_history(h,latest,args.history)
            torch.testing.assert_close(runner.obs['actor'][1:],expected[1:],atol=2e-5,rtol=1e-5)
            reset_h=torch.cat([x.repeat(1,args.history) for x in latest[:1].split([w for _,w in actor_terms(False)],-1)],-1)
            torch.testing.assert_close(runner.obs['actor'][:1],reset_h,atol=2e-5,rtol=1e-5)
            sites,_=b.robot.find_sites(('FL','FR','RL','RR'),preserve_order=True)
            centers,_=runner.field.feet(b.state(),b.pose())
            fk=float((centers-b.robot.data.site_pos_w[:,sites]).abs().max())
            assert fk<2e-4
            data=dict(reset_boundary=True,history_parity=True,mirror=True,foot_fk_endpoint_error=fk,
                      gait_joint_gradient=float(grads[0][:,10:22].norm()),contact_gradient=float(grads[1].norm()),
                      real_valid=result['valid'],truncated=result['truncated'])
            (p/'validation.json').write_text(json.dumps(data,indent=2)+'\n')
            print(json.dumps(data,indent=2))
        finally:env.close()


if __name__=='__main__':
    main()
