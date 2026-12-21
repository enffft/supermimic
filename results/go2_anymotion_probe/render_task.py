"""Kinematic standing-to-1m-button preview with AnyTO wall-transfer and press segments."""
import json
from pathlib import Path
import subprocess
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.transition import Transition, smooth
from supermimic.push_elevator.contact_planning.configuration import rotation

root=Path(__file__).parent
_,p=build_plant(visual=True)
m,d=p.model,p.data
for name in ("button_0","button_1"):
    m.body(name).pos[2]+=.25
mj.mj_setConst(m,d)
button_qadr=int(m.joint("button_0").qposadr[0])
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
plan=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
connector=json.load(open(root/"press_connector.json"))
old=[Transition.from_dict(r) for r in plan["edges"]]
new=[Transition.from_dict(r) for r in connector["edges"]]
records=[]
clock=0.
def record(q,stage,*,button=False,dt=.02,source="IK"):
    global clock
    p.place(np.asarray(q))
    if button:
        x=d.geom_xpos[p.foot[0],0]
        displacement=float(np.clip(x+p.radius[0]+.004,0,.0035))
        # Cap can move only when the sphere reaches its small circular region.
        if np.linalg.norm(d.geom_xpos[p.foot[0],1:]-np.array([0.,1.]))>.025:
            displacement=0.
        d.qpos[button_qadr]=displacement
        mj.mj_forward(m,d)
    else: displacement=0.
    bad=p.contacts()[2]
    forbidden=[]
    for pair in bad:
        if button and any("cap_0" in s for s in pair) and any("FL_foot_collision" in s for s in pair):
            continue
        forbidden.append(pair)
    records.append(dict(t=clock,stage=stage,source=source,qpos=d.qpos.copy().tolist(),button_displacement=displacement,forbidden=forbidden,clearance_m=p.clearance(),joint_margin_rad=float(np.min(np.minimum(d.qpos[7:19]-p.limit[:,0],p.limit[:,1]-d.qpos[7:19])))))
    clock+=dt

def interpolate_initial():
    q0=np.asarray(plan["normal_reset_pose"])
    p.place(q0)
    feet0=d.geom_xpos[p.foot].copy()
    q1=old[0].start.pose
    p.place(q1)
    feet1=d.geom_xpos[p.foot].copy()
    for s in np.linspace(0,1,31,endpoint=False):
        f=smooth(s)
        R=rotation(q0)*Rotation.from_rotvec((rotation(q0).inv()*rotation(q1)).as_rotvec()*f)
        q,ok=p.ik.qpos((1-f)*q0[:3]+f*q1[:3],R,(1-f)*feet0+f*feet1,(1-f)*q0[7:]+f*q1[7:])
        assert ok.all()
        record(q,"Standing and settling")
def add_edge(e,label):
    prev=e.start.joint_positions
    for phase,T in enumerate(e.seconds):
        for t in np.arange(0,T,.02):
            r,centers,_,_,_=e.reference(p,phase,t/T)
            q,ok=p.ik.qpos(r[:3],rotation(r),centers,prev)
            assert ok.all(),label
            prev=q[7:]
            record(q,label)
def sample_to(z,t):
    dur=z["T"]; cum=np.r_[0,np.cumsum(dur)]
    t=np.clip(t,0,cum[-1])
    phase=min(np.searchsorted(cum[1:],t,side="right"),len(dur)-1)
    get=lambda k:z[f"p{phase}_{k}"]
    Q,V,A,Am,Fs,Fm=(get(k) for k in ("Q","V","A","Am","Fs","Fm"))
    h=dur[phase]/(Q.shape[1]-1)
    k=min(int((t-cum[phase])/h),Q.shape[1]-2)
    s=np.clip((t-cum[phase])/h-k,0,1)
    q,v,a=poly(Q[:,k],V[:,k]*SV,A[:,k]*SA,Am[:,k]*SA,A[:,k+1]*SA,h,s,tree.integrate_num)
    q=q[[0,1,2,6,3,4,5,*range(7,19)]]
    F=(2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    return q,v,a,F,phase
def add_to(filename,label,*,button=False,reverse=False):
    z=np.load(root/filename)
    T=sum(z["T"])
    values=np.arange(0,T,.02)
    if reverse: values=T-values
    for t in values:
        q,*_=sample_to(z,t)
        record(q,label,button=button,source="AnyTO")
    return sample_to(z,0 if reverse else T)[0]

interpolate_initial()
for i,e in enumerate(old):
    if i==22:
        add_to("second_swing_candidate.npz","Second forefoot transfer",button=False)
    else:
        add_edge(e,"Ground approach" if i<21 else ("First forefoot on wall" if i==21 else "Raise first forefoot"))
for i,e in enumerate(new):
    add_edge(e,"Raise brace to button height")
for _ in range(30):
    record(new[-1].end.pose,"Dual forefoot brace")
qpress=add_to("button_press_candidate.npz","Release FL and press 1m button",button=True)
for _ in range(25):
    record(qpress,"Button pressed (prescribed travel)",button=True,source="AnyTO")
qreturn=add_to("button_press_candidate.npz","Return FL to wall",button=True,reverse=True)
for _ in range(40):
    record(qreturn,"Dual forefoot brace restored")

forbidden=[r for r in records if r["forbidden"]]
summary={"frames":len(records),"duration_s":clock,"forbidden_frames":len(forbidden),"first_forbidden":forbidden[:3],"min_head_calf_clearance_m":min(r["clearance_m"] for r in records),"min_joint_margin_rad":min(r["joint_margin_rad"] for r in records),"max_button_displacement_mm":1000*max(r["button_displacement"] for r in records)}
(root/"full_kinematic_preview.json").write_text(json.dumps({"summary":summary,"frames":records},indent=2))
print(summary,flush=True)

# Split-screen visual with explicit reference status. This uses prescribed configuration playback.
def view(renderer,azimuth):
    cam=mj.MjvCamera()
    cam.lookat[:]=[min(-.1,d.qpos[0]+.25),0,.52]
    cam.azimuth=azimuth
    cam.elevation=-12
    cam.distance=1.85 if d.qpos[0]<-.55 else 1.65
    renderer.update_scene(d,camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    return Image.fromarray(renderer.render())
def draw_frame(renderer,row):
    d.qpos[:]=row["qpos"]
    d.qvel[:]=0
    mj.mj_forward(m,d)
    out=Image.new("RGB",(1280,440),(24,29,40))
    out.paste(view(renderer,90),(0,40))
    out.paste(view(renderer,45),(640,40))
    draw=ImageDraw.Draw(out)
    draw.text((14,8),f"KINEMATIC PREVIEW | {row['source']} | {row['stage']} | t={row['t']:.2f}s",fill="white")
    draw.text((14,23),f"Button travel (prescribed) {row['button_displacement']*1000:.2f} mm | Forbidden contacts: {len(row['forbidden'])}",fill="white")
    return out
with mj.Renderer(m,height=400,width=640) as renderer:
    draw_frame(renderer,max(records,key=lambda r:r["button_displacement"])).save(root/"button_press_preview.png")
    with subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-threads","1","-f","rawvideo","-pixel_format","rgb24","-video_size","1280x440","-framerate","25","-i","-","-c:v","libx264","-threads","1","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(root/"standing_to_button_preview.mp4")],stdin=subprocess.PIPE) as proc:
        # 3x playback speed, with full-rate final wall and pressing sequence.
        indices=list(range(0,len(records),3))
        first_brace=next(i for i,r in enumerate(records) if r["stage"]=="First forefoot on wall")
        indices=list(range(0,first_brace,6))+list(range(first_brace,len(records),2))
        for i in indices:
            proc.stdin.write(draw_frame(renderer,records[i]).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError("ffmpeg failed")
print("Preview ready",flush=True)
