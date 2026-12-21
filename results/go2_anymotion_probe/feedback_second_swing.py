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

from supermimic.push_elevator.contact_planning.execution import Controller,longest
frame=json.load(gzip.open("results/go2_contact_planning_v1/trajectories/physical_execution.json.gz"))["frames"][2600]
times=np.arange(0,cum[-1]+0.02,0.02)
refs=[ref(min(t,cum[-1])) for t in times]
end=refs[-1]
all_results={}
for label,ik,stance,guard in (("feedback_joint",False,0.0,0.0),("feedback_ik",True,0.7,0.015)):
    p.command_limits=np.column_stack((lo,hi))
    control=Controller(p,feedback=True,torque_mode="offset",stance_tracking=stance,clearance_guard=guard)
    control.reset(np.asarray(frame["pose"]))
    d.qvel[:18]=frame["velocity"]
    mj.mj_forward(m,d)
    control.previous_torque=np.asarray(frame["feedforward_torques_nm"])
    control.previous_reference=np.asarray(frame["joint_reference_rad"])
    trace=[]
    for t,rr in list(zip(times,refs))+[(t,end) for t in np.arange(times[-1]+0.02,times[-1]+5.02,0.02)]:
        phase,q,v,F,_,tau,_,_,_,feet=rr
        normal=edge.start.contact_normals if phase<2 else edge.end.contact_normals
        support=np.ones(4,dtype=bool)
        if phase==1: support[edge.swing_leg]=False
        kinds=p.kinds(normal,support)
        scales=support.astype(float)
        if phase!=1:
            scales[edge.swing_leg]=np.clip(F[edge.swing_leg]@normal[edge.swing_leg]/5,0,1)
        row=control.step(q,feet,kinds,scales,tau,use_ik=ik)
        row["t"]=float(t)
        trace.append(row)
        if row["pairs"] or row["fallen"]:
            break
    result={"duration_s":len(trace)*p.dt,"collision":trace[-1]["pairs"],"dual_time_s":p.dt*sum(min(r["force_wall"][:2])>=2.5 for r in trace),"stable_time_s":p.dt*longest([r["stable"] and min(r["force_wall"][:2])>=2.5 and min(r["force_ground"][2:])>=2.5 for r in trace]),"last_force_wall_N":trace[-1]["force_wall"],"last_force_ground_N":trace[-1]["force_ground"]}
    print(label,result,flush=True)
    all_results[label]={"summary":result,"rows":trace}
(root/"second_swing_feedback_audit.json").write_text(json.dumps(all_results,indent=2))
