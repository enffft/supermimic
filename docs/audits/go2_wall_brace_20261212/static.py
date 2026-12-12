"""Sliding sphere on a wall, with rotation locked and constant external loads."""

import csv
from pathlib import Path

import mujoco as mj

xml = """<mujoco>
<option timestep=".002" gravity="0 0 0" {opt}/>
<worldbody>
<geom type="box" pos="-.035 0 0" size=".035 1.1 1.25" priority="2" condim="3" friction=".65 .005 .001"/>
<body pos=".022 0 .8">
<joint type="slide" axis="1 0 0"/>
<joint type="slide" axis="0 0 1"/>
<geom type="sphere" size=".022" mass="1.5" priority="1" condim="6" friction="1 .005 .0005"/>
</body></worldbody></mujoco>"""
with Path(__file__).with_name("static.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["mode", "tangential_N", "normal_N", "drift_mm_in_1s"])
    for force in (0, 6, 12, 14):
        for mode, opt in [
            ("base", ""),
            ("ns", 'noslip_iterations="10"'),
            ("ell", 'cone="elliptic"'),
            ("imp", 'cone="elliptic" impratio="10"'),
        ]:
            m = mj.MjModel.from_xml_string(xml.format(opt=opt))
            d = mj.MjData(m)
            d.qfrc_applied[0] = -20
            mj.mj_step(m, d, nstep=500)
            assert d.ncon == 1 and abs(d.contact[0].friction[0] - 0.65) < 1e-6
            d.qfrc_applied[1] = -force
            z = d.qpos[1]
            mj.mj_step(m, d, nstep=500)
            row = [mode, force, 20, round(1000 * (z - d.qpos[1]), 4)]
            w.writerow(row)
            print(*row)
