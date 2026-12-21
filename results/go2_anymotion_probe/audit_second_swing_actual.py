"""Independent native MuJoCo audit and pure position PD playback of AnyTO pilot."""
import json,gzip
from pathlib import Path
import numpy as np
import mujoco as mj
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.transition import Transition
from supermimic.push_elevator.contact_planning.configuration import rotation

root=Path(__file__).parent
env,p=build_plant()
m,d=p.model,p.data
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
edge=Transition.from_dict(json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))["edges"][22])
z=np.load(root/"second_swing_actual_candidate.npz")
dur=z["T"]
cum=np.r_[0,np.cumsum(dur)]
tomj=lambda x: np.asarray(x)[[0,1,2,6,3,4,5,*range(7,19)]]
lo=np.maximum(p.command_limits[:,0],p.offset-1.30)
hi=np.minimum(p.command_limits[:,1],p.offset+1.30)
def sample(t):
    phase=min(np.searchsorted(cum[1:],t,side="right"),2)
    get=lambda k: z[f"p{phase}_{k}"]
    Q,V,A,Am,Fs,Fm=(get(k) for k in ("Q","V","A","Am","Fs","Fm"))
    h=dur[phase]/(Q.shape[1]-1)
    k=min(int((t-cum[phase])/h),Q.shape[1]-2)
    s=np.clip((t-cum[phase])/h-k,0,1)
    q,v,a=poly(Q[:,k],V[:,k]*SV,A[:,k]*SA,Am[:,k]*SA,A[:,k+1]*SA,h,s,tree.integrate_num)
    F=(2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    return phase,tomj(q),v,a,F
def ref(t):
    phase,q,v,a,F=sample(t)
    d.qpos[:19]=q;d.qvel[:18]=v
    mj.mj_forward(m,d)
    d.qacc[:18]=a
    load=np.zeros(m.nv)
    mj.mj_rne(m,d,1,load)
    normals=edge.start.contact_normals if phase<2 else edge.end.contact_normals
    jt=np.zeros((3,m.nv))
    for i,g in enumerate(p.foot):
        point=d.geom_xpos[g]-p.radius[i]*normals[i]
        mj.mj_jac(m,d,jt,None,point,m.geom_bodyid[g])
        load-=jt.T@F[i]
    tau=load[6:18]
    target=q[7:]+(tau+p.kd*v[6:])/p.kp
    bad=p.contacts()[2]
    return phase,q,v,F,load[:6],tau,target,p.clearance(),bad,d.geom_xpos[p.foot].copy()
def save_metrics():
    records=[]
    times=np.r_[np.arange(0,cum[-1],0.004),cum[-1]]
    for t in times:
        phase,q,v,F,res,tau,target,gap,bad,feet=ref(t)
        normal=edge.start.contact_normals if phase<2 else edge.end.contact_normals
        fn=np.sum(F*normal,axis=1)
        tang=F-fn[:,None]*normal
        mu=np.where(normal[:,2]>0.5,p.friction[1],p.friction[2])
        cone=np.linalg.norm(tang,axis=1)-mu*fn
        records.append({"t":float(t),"phase":int(phase),"base_residual_N":float(np.linalg.norm(res[:3])),"base_residual_Nm":float(np.linalg.norm(res[3:])),"head_calf_gap_m":float(gap),"forbidden":bad,"torque_ratio":float(np.max(np.abs(tau)/p.torque_bounds[:,1])),"command_violation_rad":float(max(0,np.max(lo-target),np.max(target-hi))),"min_normal_N":float(fn.min()),"friction_excess_N":float(max(0,cone.max())),"q":q.tolist(),"foot_pos":feet.tolist()})
    maxfields=("base_residual_N","base_residual_Nm","torque_ratio","command_violation_rad","friction_excess_N")
    out={"samples":len(records),"max":{k:max(r[k] for r in records) for k in maxfields},"p95":{k:float(np.percentile([r[k] for r in records],95)) for k in maxfields},"min_clearance_m":min(r["head_calf_gap_m"] for r in records),"min_normal_N":min(r["min_normal_N"] for r in records),"forbidden_frames":sum(bool(r["forbidden"]) for r in records)}
    return out,records
dense,records=save_metrics()
# Precompute all controls in a separate scratch state before physical replay.
times=np.arange(0,cum[-1]+0.02,0.02)
refs=[ref(min(t,cum[-1])) for t in times]
end=refs[-1]
frame=json.load(gzip.open("results/go2_contact_planning_v1/trajectories/physical_execution.json.gz"))["frames"][2600]
p.place(np.array(frame["pose"]))
d.qvel[:18]=frame["velocity"]
mj.mj_forward(m,d)
history=[]
def advance(t,target,q,stage):
    bad=p.step(np.clip(target,lo,hi))
    ground,wall,_=p.contacts()
    pos_err=float(np.linalg.norm(d.qpos[:3]-q[:3]))
    rot_err=float(np.degrees((rotation(q).inv()*rotation(d.qpos)).magnitude()))
    history.append({"t":float(t),"stage":stage,"ground":ground.tolist(),"wall":wall.tolist(),"collision":bad,"base_error_m":pos_err,"orientation_error_deg":rot_err,"base_speed":float(np.linalg.norm(d.qvel[:3])),"angular_speed":float(np.linalg.norm(d.qvel[3:6])),"foot_pos":d.geom_xpos[p.foot].tolist(),"qpos":d.qpos[:19].tolist()})
# Exact nominal start, then 0.5s of the same PD target before executing the planned transition.

for t,rr in zip(times,refs):
    advance(t,rr[6],rr[1],"transition")
for t in np.arange(times[-1]+0.02,times[-1]+2.02,0.02):
    advance(t,end[6],end[1],"hold")
collision_rows=[r for r in history if r["collision"]]
hold=[r for r in history if r["stage"]=="hold"]
valid=[min(r["wall"][:2])>=2.5 and min(r["ground"][2:])>=2.5 and not r["collision"] and r["base_speed"]<0.1 and r["angular_speed"]<0.45 for r in hold]
physical={"time_s":float(times[-1]+2),"collision_steps":len(collision_rows),"first_collision":collision_rows[0] if collision_rows else None,"dual_front_load_seconds":0.02*sum(min(r["wall"][:2])>=2.5 for r in history),"hold_valid_fraction":float(np.mean(valid)),"max_base_error_m":max(r["base_error_m"] for r in history),"max_orientation_error_deg":max(r["orientation_error_deg"] for r in history),"last_step":history[-1]}
out={"dense":dense,"physical":physical,"dense_records":records,"physical_records":history}
(root/"second_swing_actual_audit.json").write_text(json.dumps(out,indent=2))
print(json.dumps({"dense":dense,"physical":physical},indent=2))
