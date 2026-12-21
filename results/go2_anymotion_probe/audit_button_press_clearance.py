"""Real cap simulation for the isolated AnyTO press segment, including PD gain comparison."""
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.configuration import ContactConfiguration, rotation

root=Path(__file__).parent
_,p=build_plant()
m,d=p.model,p.data
for name in ("button_0","button_1"):
    m.body(name).pos[2]+=.25
mj.mj_setConst(m,d)
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
z=np.load(root/"button_press_clearance_candidate.npz")
dur=z["T"];cum=np.r_[0,np.cumsum(dur)]
connector=json.load(open(root/"press_connector.json"))
start=ContactConfiguration.from_dict(connector["edges"][-1]["end"])
normals=start.contact_normals
cap_id=m.geom("cap_0").id
button_qadr=int(m.joint("button_0").qposadr[0])
refdata=mj.MjData(m)
def ref(t):
    t=float(np.clip(t,0,cum[-1]))
    phase=min(np.searchsorted(cum[1:],t,side="right"),2)
    get=lambda k:z[f"p{phase}_{k}"]
    Q,V,A,Am,Fs,Fm=(get(k) for k in ("Q","V","A","Am","Fs","Fm"))
    h=dur[phase]/(Q.shape[1]-1)
    k=min(int((t-cum[phase])/h),Q.shape[1]-2)
    s=np.clip((t-cum[phase])/h-k,0,1)
    q,v,a=poly(Q[:,k],V[:,k]*SV,A[:,k]*SA,Am[:,k]*SA,A[:,k+1]*SA,h,s,tree.integrate_num)
    q=q[[0,1,2,6,3,4,5,*range(7,19)]]
    F=(2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    refdata.qpos[:19]=q
    refdata.qvel[:18]=v
    mj.mj_forward(m,refdata)
    refdata.qacc[:18]=a
    load=np.zeros(m.nv)
    mj.mj_rne(m,refdata,1,load)
    J=np.zeros((3,m.nv))
    for i,g in enumerate(p.foot):
        mj.mj_jac(m,refdata,J,None,refdata.geom_xpos[g]-p.radius[i]*normals[i],m.geom_bodyid[g])
        load-=J.T@F[i]
    return q,v,load[6:18],load[:6],F
dense=[ref(t) for t in np.r_[np.arange(0,cum[-1],.004),cum[-1]]]
print("dense peak base residual",max(np.linalg.norm(r[3][:3]) for r in dense),max(np.linalg.norm(r[3][3:]) for r in dense),flush=True)
all_results={}
for kp,kd in ((40.,1.),(65.,2.5)):
    m.actuator_gainprm[:,0]=kp
    m.actuator_biasprm[:,1]=-kp
    m.actuator_biasprm[:,2]=-kd
    m.actuator_biasprm[:,0]=0
    p.place(start.pose)
    history=[]
    # Allow the supporting contacts to settle, then use 50Hz equivalent PD commands.
    schedule=[(-.4+i*.02,0.) for i in range(20)]
    schedule+=[(t,t) for t in np.arange(0,cum[-1],.02)]
    schedule+=[(cum[-1]+i*.02,cum[-1]) for i in range(50)]
    for t,tr in schedule:
        q,v,tau,_,F=ref(tr)
        target=np.clip(q[7:]+(tau+kd*v[6:])/kp,*p.command_limits.T)
        d.ctrl[:]=target[p.order]
        collision=set()
        peak=0.
        for _ in range(p.nsub):
            mj.mj_step(m,d)
            for pair in p.contacts()[2]:
                expected=any("cap_0" in a for a in pair) and any("FL_foot_collision" in a for a in pair)
                if not expected: collision.add(pair)
            peak=max(peak,d.qpos[button_qadr])
        mj.mj_forward(m,d)
        ground,wall,_=p.contacts()
        history.append({"t":float(t),"qpos":d.qpos.tolist(),"button_mm":float(d.qpos[button_qadr]*1000),"peak_mm":float(peak*1000),"wall":wall.tolist(),"ground":ground.tolist(),"forbidden":sorted(collision),"base_error_m":float(np.linalg.norm(q[:3]-d.qpos[:3])),"orientation_error_deg":float(np.degrees((rotation(q).inv()*rotation(d.qpos)).magnitude()))})
        if collision or d.qpos[2]<.17:break
    summary={"kp":kp,"kd":kd,"duration_s":len(history)*.02,"max_button_mm":max(r["peak_mm"] for r in history),"physical_trigger":max(r["peak_mm"] for r in history)>=2.5,"forbidden":history[-1]["forbidden"],"last_base_error_m":history[-1]["base_error_m"]}
    print(summary,flush=True)
    all_results[str(kp)]={"summary":summary,"rows":history}
(root/"button_press_clearance_physics.json").write_text(json.dumps(all_results,indent=2))
