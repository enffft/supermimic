"""Compare the exact compiled native Go2 rigid-body model against AnyTO."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import mujoco as mj
import numpy as np
from anyto import RigidBodyTree
from supermimic.push_elevator.contact_planning.plant import build_plant

def arr(x):
    return " ".join(str(float(v)) for v in x)

env, plant = build_plant()
m, d = plant.model, plant.data
root = ET.Element("mujoco")
ET.SubElement(root,"compiler", angle="radian")
world = ET.SubElement(root,"worldbody")
bodies = {}
for i in range(1,m.nbody):
    parent = int(m.body_parentid[i])
    if i != plant.root and parent not in bodies:
        continue
    body = ET.SubElement(bodies.get(parent,world),"body", name=m.body(i).name, pos=arr(m.body_pos[i]), quat=arr(m.body_quat[i]))
    bodies[i] = body
    if m.body_mass[i] > 0:
        ET.SubElement(body,"inertial", pos=arr(m.body_ipos[i]), quat=arr(m.body_iquat[i]), mass=str(m.body_mass[i]), diaginertia=arr(m.body_inertia[i]))
    for j in range(m.body_jntadr[i],m.body_jntadr[i]+m.body_jntnum[i]):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            ET.SubElement(body,"freejoint")
        else:
            assert m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
            ET.SubElement(body,"joint",type="hinge",name=m.joint(j).name,pos=arr(m.jnt_pos[j]),axis=arr(m.jnt_axis[j]),range=arr(m.jnt_range[j]))
    for n,g in enumerate(plant.foot):
        if m.geom_bodyid[g]==i:
            ET.SubElement(body,"site",name=f"foot{n}",pos=arr(m.geom_pos[g]))
xml = ET.tostring(root,encoding="unicode")
(Path(__file__).parent / "go2_compiled_tree.xml").write_text(xml)
tree = RigidBodyTree(xml)
assert (tree.nq, tree.nv) == (19,18)
for j in range(1,13):
    name=m.joint(j).name
    spec=tree.joints[tree.get_joint_id(name)]
    assert spec.idx_q==m.jnt_qposadr[j] and spec.idx_v==m.jnt_dofadr[j]
    tree.set_armature(name, m.dof_armature[spec.idx_v])
q,v,a = ca.SX.sym("q",19),ca.SX.sym("v",18),ca.SX.sym("a",18)
R,p,fp=tree.sx_frames_fk(q)
fids=[tree.get_frame_id(f"foot{i}") for i in range(4)]
js=[tree.sx_frame_jacobian_lwa(R,p,fp[k],k) for k in fids]
fn=ca.Function("check",[q,v,a],[tree.sx_rnea(q,v,a),ca.horzcat(*[fp[k] for k in fids]),*js])
plan=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
nodes=[("standing",plan["normal_reset_pose"])]
for k in (21,22,23):
    for name in ("start","lift","land","end"):
        row=plan["edges"][k][name]
        nodes.append((f"edge{k+1}_{name}",row["base_pose"]+row["joint_positions"]))
rng=np.random.default_rng(42)
stats=[]
for name,pose in nodes:
    d.qpos[:19]=pose
    qany=np.asarray(pose)[[0,1,2,4,5,6,3,*range(7,19)]]
    for mode in ("static","dynamic"):
        vel=np.zeros(18) if mode=="static" else rng.normal(0,0.6,18)
        acc=np.zeros(18) if mode=="static" else rng.normal(0,2.0,18)
        d.qvel[:18]=vel
        mj.mj_forward(m,d)
        d.qacc[:18]=acc
        expected=np.zeros(m.nv)
        mj.mj_rne(m,d,1,expected)
        tau,feet,*jac=fn(qany,vel,acc)
        maxjac=0.
        maxwrench=0.
        for n,g in enumerate(plant.foot):
            jv,jw=np.zeros((3,m.nv)),np.zeros((3,m.nv))
            mj.mj_jac(m,d,jv,jw,d.geom_xpos[g],m.geom_bodyid[g])
            maxjac=max(maxjac,float(np.abs(np.asarray(jac[n])-np.vstack((jv,jw))[:,:18]).max()))
            for normal in ([0,0,1],[-1,0,0]):
                off=-plant.radius[n]*np.asarray(normal)
                force=rng.normal(0,20,3)
                wrench=np.r_[force,np.cross(off,force)]
                mj.mj_jac(m,d,jv,None,d.geom_xpos[g]+off,m.geom_bodyid[g])
                maxwrench=max(maxwrench,float(np.abs(np.asarray(jac[n]).T@wrench-jv[:,:18].T@force).max()))
        stats.append({"pose":name,"mode":mode,"fk_max_m":float(np.abs(np.asarray(feet).T-d.geom_xpos[plant.foot]).max()),"rnea_max":float(np.abs(np.asarray(tau).ravel()-expected[:18]).max()),"jac_max":maxjac,"wrench_max":maxwrench})
out={"mass_anyto_kg":tree.mass,"mass_mujoco_kg":float(sum(m.body_mass[i] for i in bodies)),"nq":tree.nq,"nv":tree.nv,"rows":stats,"maxima":{k:max(r[k] for r in stats) for k in ("fk_max_m","rnea_max","jac_max","wrench_max")}}
(Path(__file__).parent / "go2_probe.json").write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
