"""Connect historical full wall brace to the physically validated 1 m button configuration."""
import gzip,itertools,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.contact_planning.plant import ContactPlant
from supermimic.push_elevator.contact_planning.configuration import ContactConfiguration, rotation
from supermimic.push_elevator.contact_planning.equilibrium import Equilibrium
from supermimic.push_elevator.contact_planning.transition import TransitionSolver

root=Path(__file__).parent
cfg=ppo.settings()
ppo.configure_independent_mani(cfg,"full")
cfg["seed"]=2026
env=ppo.build_env(cfg,backend="mujoco",num_envs=1,visual=False,reset=0,key=TaskKey(90,.75,0.,"FL"))
p=ContactPlant(env)
# The currently configured training bank has no exact 1.0 m brace entry.
# Move only the two mechanical button bodies in this scratch model.
for name in ("button_0", "button_1"):
    p.model.body(name).pos[2] += .25
mj.mj_setConst(p.model,p.data)
eq=Equilibrium(p)
solver=TransitionSolver(eq)
plan=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
start=ContactConfiguration.from_dict(plan["edges"][-1]["end"])
bank=json.load(gzip.open("results/push_elevator_configuration/configuration_bank.json.gz"))
row=next(r for r in bank["tasks"] if tuple(r["key"][k] for k in ("slope","distance","lateral","leg"))==(90,1.,0.,"FL"))
candidate=next(c for c in row["candidates"] if c["physics_press_valid"])
target=np.array(candidate["contact_points"][0])
target_normal=np.array(candidate["contact_normals"][0])
target[2:]=start.contact_positions[2:]
target_pose=np.array(candidate["qpos"][0])
mask=np.ones(4,dtype=bool)
last=eq.fit(target,target_normal,mask,target_pose,target_pose[7:])
print("target fit",last is not None,flush=True)
if last is None:
    near=eq.solve(target,target_normal,mask,target_pose,max_results=3)
    if not near:
        raise RuntimeError("target support not feasible in current model")
    last=near[0]
# Try the small rear adjustments before moving the wall feet up.
orders=[(0,1),(1,0)]
best=None
for order in orders:
    current=start
    edges=[]
    for step,leg in enumerate(order):
        goal=current.contact_positions.copy()
        goal[leg]=target[leg]
        f=(step+1)/len(order)
        ref=current.pose.copy()
        ref[:3]=(1-f)*start.base_pose[:3]+f*last.configuration.base_pose[:3]
        rr=rotation(start.pose)
        ref[3:7]=(rr*Rotation.from_rotvec((rr.inv()*rotation(last.configuration.pose)).as_rotvec()*f)).as_quat(scalar_first=True)
        candidates=[last] if step==len(order)-1 else eq.solve(goal,target_normal,mask,ref,budget=24,max_results=5)
        edge=None
        for c in candidates:
            edge=solver.solve(current,c.configuration,leg)
            if edge is not None:break
        if edge is None:
            print("order failed",order,"step",step,"leg",leg,flush=True)
            break
        edges.append(edge)
        current=edge.end
        print("connected",order,"step",step,"leg",leg,flush=True)
    if len(edges)==len(order):
        best=edges
        break
if best is None:
    raise RuntimeError("single-foot connector not found")
out={"edges":[e.to_dict() for e in best],"press_candidate":candidate,"target_pose":target_pose.tolist(),"counts":dict(eq.count)}
(root/"press_connector.json").write_text(json.dumps(out,indent=2))
print("connected to button brace",flush=True)
