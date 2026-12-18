"""Flat heightfield contact normals: MuJoCo C vs MuJoCo Warp, same model, same poses.
Run from the repo root: python docker/rocm/hfield_normals.py [poses=2000] [grid_spacing=0.1]
A mesh (XgoDuck's left foot) on a free body rests just into a FLAT heightfield (all elevations 0) at random x/y/yaw with a small
random tilt and 1-3 mm penetration. On a flat surface every contact normal should be (0, 0, 1)."""
import sys
import numpy as np
import mujoco
import warp as wp
import mujoco_warp as mjw

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1   # grid spacing (m), as mjlab's horizontal_scale
n = int(round(8.0 / SCALE)) + 1
import os
FOOT = os.path.abspath("src/mjlab_microduck/robot/xgoduck/assets/left_ankle.stl")
xml = f"""<mujoco><compiler meshdir="/"/>
<asset><mesh name="foot" file="{FOOT}"/><hfield name="hf" nrow="{n}" ncol="{n}" size="4 4 0.1 0.1"/></asset>
<worldbody><geom type="hfield" hfield="hf"/>
<body name="foot" pos="0 0 0.1"><freejoint/><geom type="mesh" mesh="foot" density="1000"/></body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
m.hfield_data[:] = 0.0
d = mujoco.MjData(m)
rng = np.random.default_rng(0)
vert = m.mesh_vert[m.mesh_vertadr[0]:m.mesh_vertadr[0] + m.mesh_vertnum[0]]
gpos, gquat = m.geom_pos[1].copy(), m.geom_quat[1].copy()
qpos = np.zeros((N, 7))
for i in range(N):
    yaw = rng.uniform(-np.pi, np.pi); tilt = np.deg2rad(rng.uniform(-3, 3, 2))
    q = np.zeros(4); mujoco.mju_euler2Quat(q, np.array([tilt[0], tilt[1], yaw]), "xyz")
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, gquat); Rg = Rg.reshape(3, 3)
    world = (R @ (Rg @ vert.T + gpos[:, None])).T
    qpos[i, :3] = [rng.uniform(-3, 3), rng.uniform(-3, 3), -world[:, 2].min() - rng.uniform(0.001, 0.003)]
    qpos[i, 3:] = q

def summarize(label, nz, per_pose_min):
    nz = np.abs(np.asarray(nz))
    print(f"{label}: {len(nz)} contacts; |normal z| < 0.9999: {np.mean(nz < 0.9999):.2%}, < 0.99: {np.mean(nz < 0.99):.2%}, "
          f"< 0.9: {np.mean(nz < 0.9):.2%}, < 0.5: {np.mean(nz < 0.5):.2%}; poses with any contact < 0.9: "
          f"{np.mean(np.asarray(per_pose_min) < 0.9):.2%}")

nzc, minc = [], []
for i in range(N):
    d.qpos[:] = qpos[i]; mujoco.mj_forward(m, d)
    z = [abs(d.contact[k].frame[2]) for k in range(d.ncon)]
    nzc += z; minc.append(min(z) if z else 1.0)
summarize(f"MuJoCo C {mujoco.__version__}", nzc, minc)

wp.init()
mw = mjw.put_model(m)
dw = mjw.make_data(m, nworld=N, nconmax=64, njmax=256)
wp.copy(dw.qpos, wp.array(qpos.astype(np.float32), dtype=float))
mjw.kinematics(mw, dw); mjw.collision(mw, dw)
nacon = int(dw.nacon.numpy()[0])
frame = dw.contact.frame.numpy()[:nacon]; wid = dw.contact.worldid.numpy()[:nacon]
nzw = np.abs(frame[:, 0, 2]); minw = np.ones(N)
np.minimum.at(minw, wid, nzw)
summarize("MuJoCo Warp", nzw, minw)
both = (np.array(minc) < 0.9) & (minw < 0.9)
print(f"poses bad (< 0.9) in C: {np.sum(np.array(minc) < 0.9)}, in Warp: {np.sum(minw < 0.9)}, in both: {both.sum()}")
