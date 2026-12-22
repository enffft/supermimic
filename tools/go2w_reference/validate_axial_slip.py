"""Validate axial-slip kinematics, reward gates, and the V9 LR schedule."""
import argparse
import copy
import json
import sys
from pathlib import Path
import torch

from reference_source import aligned_source, TOOL_DIR


def run(args):
    from go2w_supermimic.core.wheel_axial_slip import axial_velocity, wheel_kinematics, slip_cost, env_axial_slip
    from go2w_supermimic.core.rolling_rewards import rolling_costs
    from go2w_supermimic.core.terrain_posture import posture_cost
    from go2w_supermimic.core.precision_optimization import load_config, TERRAIN_TYPES
    from go2w_supermimic.core.imagine import reward_terms
    from go2w_supermimic.core.train import actor_learning_rate

    config = json.loads((TOOL_DIR/"motion_estimation_config.json").read_text())
    precision = load_config(str(TOOL_DIR/"precision_optimization_config.json"))
    precision["adaptive_leg_motion"] = config["adaptive_leg_motion"]
    precision["wheel_axial_slip"] = config["wheel_axial_slip"]
    slip = config["wheel_axial_slip"]
    device = args.device
    default = torch.tensor([0.,.9,-1.8]*4, device=device)
    state = torch.zeros(1,38,device=device)
    state[:,3]=-1.
    state[:,4]=.3
    state[:,34:]=.3/.086
    contact=torch.ones(1,4,device=device)
    terrain=torch.zeros(1,dtype=torch.long,device=device)
    torch.testing.assert_close(axial_velocity(state,default),torch.zeros_like(contact),atol=1e-7,rtol=0.)
    state[:,5]=.1
    assert slip_cost(state,default,contact,terrain,slip).item() > .49
    torch.testing.assert_close(slip_cost(state,default,contact*0,terrain,slip),state.new_zeros(1))
    torch.testing.assert_close(slip_cost(state,default,contact,terrain+1,slip),state.new_zeros(1))
    # Test finite difference of leg kinematics independently of MuJoCo.
    state[:,4:10]=0
    state[:,10:22]=torch.linspace(-.2,.2,12,device=device)
    state[:,22:34]=torch.linspace(-.4,.4,12,device=device)
    state=state.double();default=default.double()
    centre, axis, velocity, _=wheel_kinematics(state,default)
    perturbed=state.clone()
    perturbed[:,10:22]+=1e-6*state[:,22:34]
    torch.testing.assert_close((wheel_kinematics(perturbed,default)[0]-centre)/1e-6,velocity,atol=1e-7,rtol=1e-5)
    torch.testing.assert_close(axis[...,2],(state[:,10:22]+default).reshape(1,4,3)[...,0].sin())
    spin=state.clone();spin[:,22:34]=0;spin[:,9]=.4
    expected=torch.cross(spin[:,None,7:10].expand_as(centre),centre,dim=-1)
    torch.testing.assert_close(wheel_kinematics(spin,default)[2],expected)
    # Reflection through the sagittal plane swaps the left/right legs.
    data=torch.load(args.fixture,map_location=device,weights_only=True)
    physical=data["state"].requires_grad_(True)
    support=data["contact"].requires_grad_(True)
    default=data["default_q"]
    terrain=torch.zeros(len(physical),dtype=torch.long,device=device)
    cost=slip_cost(physical,default,support,terrain,slip)
    grad, contact_grad=torch.autograd.grad(cost.mean(),(physical,support),allow_unused=True)
    from go2w_supermimic.core.precision_optimization import normalized_huber
    direct_contact_gradient = normalized_huber(axial_velocity(physical.detach(), default)/slip["velocity_scale_m_s"])/(4*len(physical))
    norms={k:float(grad[:,a:b].norm()) for k,a,b in (("linear",4,7),("angular",7,10),("position",10,22),("velocity",22,34))}
    assert torch.isfinite(grad).all() and min(norms.values())>0 and contact_grad is None
    order=torch.tensor([1,0,3,2],device=device)
    mirrored=physical.detach().clone()
    mirrored[:,1:4]*=mirrored.new_tensor([1,-1,1])
    mirrored[:,4:7]*=mirrored.new_tensor([1,-1,1])
    mirrored[:,7:10]*=mirrored.new_tensor([-1,1,-1])
    # Physical default joint positions are themselves mirror symmetric.
    for start in (10,22):
        mirrored[:,start:start+12]=(mirrored[:,start:start+12].reshape(-1,4,3)[:,order]*mirrored.new_tensor([-1,1,1])).flatten(1)
    mirrored[:,34:38]=mirrored[:,34:38][:,order]
    torch.testing.assert_close(slip_cost(mirrored,default,support[:,order],terrain,slip),cost.detach(),atol=2e-6,rtol=2e-5)

    # Compare the old/new actual cost functions using identical unit-scale motion.
    commands=[[.3,0,0],[0,.02,0],[0,.05,0],[0,.2,0],[0,0,.02],[0,0,.1],[0,0,.4],
              [.2,.025,.05],[.3,0,0],[.1,0,0],[.3,0,0],[0,0,0]]
    s=torch.zeros(len(commands),38,device=device)
    s[:,0]=.6;s[:,3]=-1.;s[:,10:22]=.1;s[:,22:34]=.5
    s[8,1:4]=s.new_tensor([.25,0,-.968246])
    scan=s.new_zeros(len(s),273);scan[9,150]=.08
    types=torch.zeros(len(s),device=device,dtype=torch.long)
    types[8]=TERRAIN_TYPES.index("slope");types[9]=TERRAIN_TYPES.index("up")
    support_fraction=s.new_ones(len(s));support_fraction[10]=.5
    command=s.new_tensor(commands)
    adaptive=copy.deepcopy(precision)
    adaptive["adaptive_leg_motion"]["enabled"]=True
    old=copy.deepcopy(adaptive);old["adaptive_leg_motion"]["release_pure_omni"]=False
    old["wheel_axial_slip"]["enabled"]=False
    v8={k:v for k,v in precision.items() if k not in ("adaptive_leg_motion", "wheel_axial_slip")}
    outputs=[]
    for cfg in (old,adaptive,precision,v8):
        costs=rolling_costs(s,command,scan,default,cfg["rolling_gate"],cfg,types,support_fraction)
        hip=s.new_zeros(len(s),12);hip[:,::3]=1
        leg=s.new_ones(len(s),12);leg[:,::3]=0
        costs.update(hip_scale=posture_cost(hip,scan,command,types,cfg,s[:,1:4],support_fraction)/8,
                     leg_scale=posture_cost(leg,scan,command,types,cfg,s[:,1:4],support_fraction)/8)
        outputs.append(costs)
    for name in ("rolling_leg_motion","unnecessary_wheel_lift"):
        assert (outputs[1][name][1:7]==0).all()
        torch.testing.assert_close(outputs[0][name][7:],outputs[1][name][7:])
    assert (outputs[1]["hip_scale"][1:7]<=.3+1e-7).all()
    assert (outputs[1]["leg_scale"][1:7]<=.7+1e-7).all()
    for name in outputs[2]:
        torch.testing.assert_close(outputs[2][name],outputs[3][name],atol=0.,rtol=0.)
    assert outputs[2]["rolling_leg_motion"][9] == 0
    assert outputs[2]["unnecessary_wheel_lift"][9] == 0
    gates=[]
    for i,cmd in enumerate(commands):
        gates.append(dict(command=cmd,terrain=int(types[i]),support=float(support_fraction[i]),
                          before={k:float(v[i]) for k,v in outputs[0].items()},
                          after={k:float(v[i]) for k,v in outputs[1].items()},
                          restored={k:float(v[i]) for k,v in outputs[2].items()},
                          v8={k:float(v[i]) for k,v in outputs[3].items()}))

    # Real MJLab reward wrapper on a physical endpoint.
    from evaluate import configure, FixedCommand
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    control=FixedCommand();control.value=(0.,.2,0.)
    cfg=configure(checkpoint,"flat",0,control);cfg.scene.num_envs=2
    env=ManagerBasedRlEnv(cfg=cfg,device="cpu")
    try:
        env.reset(seed=2027)
        env.step(torch.zeros(2,16))
        bridge=TerrainBridge(env,TerrainField.from_env(env))
        env._go2w_posture_bridge=bridge
        physical_cpu=bridge.state();contacts=bridge.contacts()[:,:4]
        terrain_cpu=env.scene.terrain.terrain_types
        pose=bridge.pose();scan_cpu=bridge.field.scan(physical_cpu,pose)
        cmd=env.command_manager.get_command("twist")
        actual=env_axial_slip(env,slip)
        from go2w_supermimic.core.train import constants_from_bridge
        constants=constants_from_bridge(bridge)
        constants["precision_optimization"]=precision
        constants["rolling_gate_settings"]=precision["rolling_gate"]
        a=torch.zeros(2,16)
        imagined=reward_terms(physical_cpu,a,a,cmd,constants,torch.ones(2),scan=scan_cpu,
                              contact_fraction=contacts.mean(-1),terrain_type=terrain_cpu,
                              wheel_contacts=contacts)["wheel_axial_slip"]
        torch.testing.assert_close(actual,imagined,atol=1e-7,rtol=0.)
        wrapper_difference=float((actual-imagined).abs().max())
    finally:
        env.close()
    cfg=json.loads((TOOL_DIR/"v9_training_config.json").read_text())
    import argparse as ap
    schedule=ap.Namespace(**cfg);schedule.actor_schedule_start=cfg["warmup"]
    ages=[0,99,499,999,1000,10000,20000,25000,30000,35000,40000,45000]
    lr=[{"age":a,"actor_lr":actor_learning_rate(schedule,a+schedule.actor_schedule_start)} for a in ages]
    return dict(real_state_gradient_norms=norms,contact_gradient_detached=True,
                undetached_contact_gradient_l2=float(direct_contact_gradient.norm()),
                mirror=True,kinematics_finite_difference=True,gate_comparison=gates,
                real_imagined_reward_max_difference=wrapper_difference,learning_rate=lr)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    with aligned_source(args.reference,accelerated=True,optimization_config=TOOL_DIR/"precision_optimization_config.json",
                        motion_estimation_config=TOOL_DIR/"motion_estimation_config.json") as source:
        sys.path[:0]=[str(source),str(source/"scripts")]
        result=run(args)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
