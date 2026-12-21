"""Pair FL with RR and FR with RL during the floor-to-wall transfers."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.configuration import rotation
from supermimic.push_elevator.contact_planning.transition import Transition

root=Path(__file__).parent
_,plant=build_plant()
plan=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
edges=[Transition.from_dict(plan["edges"][i]) for i in (21,22)]
# Reserve a genuine 6 cm forward step of each diagonal rear foot at wall entry.
rear_reserve=.06
for i,e in enumerate(edges):
    rear=3 if i==0 else 2
    other=2 if i==0 else 3
    for c in (e.start,e.lift,e.land,e.end):
        if i==0:
            c.contact_positions[other,0]-=rear_reserve
        if c is e.start or c is e.lift:
            c.contact_positions[rear,0]-=rear_reserve
        else:
            c.contact_positions[rear,0]=edges[-1].end.contact_positions[rear,0]
        centers=c.contact_positions+plant.radius[:,None]*c.contact_normals
        q,valid=plant.ik.qpos(c.base_pose[:3],rotation(c.pose),centers,c.joint_positions)
        if not valid.all():raise RuntimeError("Diagonal wall warm start IK failed")
        c.joint_positions=q[7:]
        plant.place(q)
        f=plant.forces.evaluate(plant.kinds(c.contact_normals,np.ones(4,dtype=bool)),2.5)
        c.contact_forces=f.forces
        c.feedforward_torques=f.torque
    # For exact handoff, both edges share the intermediate one-front-foot state.
    if i==1:
        e.start=deepcopy(edges[0].end)
        e.lift.contact_positions[2]=e.start.contact_positions[2]
    e.lift.contact_mask[rear]=False
    e.land.contact_mask[rear]=False
    e.seconds=(.45,.66 if i==0 else .90,.50)
# Preserve the exact previously optimized dual-brace handoff.
edges[-1].end=Transition.from_dict(plan["edges"][22]).end
for i,e in enumerate(edges):
    print(i,"start",e.start.contact_positions.tolist(),"end",e.end.contact_positions.tolist(),flush=True)
out={"edges":[e.to_dict() for e in edges],"rear_step_m":rear_reserve,"swing_pairs":[[0,3],[1,2]]}
(root/"diagonal_wall_entry_plan.json").write_text(json.dumps(out,indent=2))
