"""Check the simulated head ToF (XGODUCK_TOF=1) before training with it.

  XGODUCK_TOF=1 python docker/rocm/tof_check.py [terrain=flat|pyramid_stairs|random_grid|pyramid_slope] [envs=16]
Holds the walking HOME pose (zero actions, no pushes, zero commands) and prints:
- actor / critic observation sizes and term order (ToF must come last, 61 + 64 = 125),
- env 0's 8 x 8 distance grid (m, row 7 = top printed first; '-' = no hit within 3.5 m) and the expected flat-ground
  distance per row from the geometry (sensor height, zone angles),
- how often the actor's ToF input changes (5 Hz hold: about every 10 policy steps),
- with the head pitched down (head_pitch +0.6 rad), the closest hit, to spot rays hitting the robot itself
  (rerun with XGODUCK_TOF_GROUPS=0,1,2 to include robot geoms).
"""

import math
import os
import sys

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks.tof import ZONE_FOVY_DEG

TASK = "Mjlab-Velocity-Rough-XgoDuck"
terrain = sys.argv[1] if len(sys.argv) > 1 else "flat"
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
cfg = load_env_cfg(TASK)
cfg.seed = 1
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {terrain: g.sub_terrains[terrain]}
g.sub_terrains[terrain].proportion = 1.0
g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 2, 2, (0.7, 1.0)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
cfg.events.pop("push_robot", None)
# HOME head: zero head-pose command (as Walk playback), no command curricula
cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
cfg.commands["head_pose"].zero_command_prob = 1.0
for _k in [k for k in cfg.curriculum if "head_pose" in k or "command" in k]:
    cfg.curriculum.pop(_k)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
om = env.observation_manager
for grp in ("actor", "critic"):
    names = om.active_terms[grp]
    dims = om.group_obs_term_dim[grp]
    print(f"{grp}: {sum(int(torch.tensor(d).prod()) for d in dims)} inputs; last terms "
          f"{list(zip(names, [tuple(d) for d in dims]))[-3:]}")
sensor = env.scene["head_tof"]
robot = env.scene["robot"]
nact = env.action_manager.total_action_dim
zero = torch.zeros(envs, nact, device="cuda:0")
obs, _ = env.reset()
tof_start = sum(int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["actor"][:-1])
changes, prev = 0, None
with torch.inference_mode():
    for t in range(60):
        obs, *_ = env.step(zero)
        cur = obs["actor"][0, tof_start:tof_start + 64].clone()
        if prev is not None and not torch.equal(cur, prev):
            changes += 1
        prev = cur
d = sensor.data.distances[0].view(8, 8).cpu()
h = float(sensor.data.pos_w[0, 2] - env.scene.terrain.env_origins[0, 2]) if hasattr(env.scene, "terrain") else float("nan")
print(f"terrain {terrain}; sensor height above the tile origin {h:.3f} m; zone-centre half-angle {ZONE_FOVY_DEG / 2:.1f} deg")
# actual ray directions in the world: expected flat-ground distance per ray from the sensor's real orientation
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402
qw = sensor.data.quat_w[0:1].expand(64, 4)
dirs_w = quat_apply(qw, sensor._local_directions)
fwd = quat_apply(sensor.data.quat_w[0:1], torch.tensor([[0.0, 0.0, -1.0]], device="cuda:0"))[0]
print(f"sensor forward axis (world) {[round(float(x), 3) for x in fwd]}: pitch {math.degrees(math.asin(-float(fwd[2]))):+.1f} deg "
      f"below horizon, yaw {math.degrees(math.atan2(float(fwd[1]), float(fwd[0]))):+.1f} deg")
exp = torch.where(dirs_w[:, 2] < -1e-3, h / (-dirs_w[:, 2]), torch.full_like(dirs_w[:, 2], -1.0)).view(8, 8).cpu()
for r in reversed(range(8)):
    cells = " ".join(f"{x:5.2f}" if x >= 0 else "    -" for x in d[r].tolist())
    ecells = " ".join(f"{x:5.2f}" if 0 <= x <= 3.5 else "    -" for x in exp[r].tolist())
    print(f"row {r}: {cells}   | expected {ecells}")
print(f"actor ToF input changed {changes} times in 59 policy steps (5 Hz hold: about 6)")
# head pitched down: does the sensor see the robot?
jn = list(robot.joint_names)
hp = jn.index("head_pitch")
q = robot.data.joint_pos.clone()
q[:, hp] += 0.6
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
env.sim.forward()
env.scene.update(dt=env.physics_dt) if hasattr(env.scene, "update") else None
sensor.update(dt=env.physics_dt) if hasattr(sensor, "update") else None
dd = sensor.data.distances
hit = dd[dd >= 0]
print(f"head pitched down 0.6 rad: closest hit {float(hit.min()) if hit.numel() else float('nan'):.3f} m, "
      f"hits {int((dd >= 0).sum())} of {dd.numel()}, groups {os.environ.get('XGODUCK_TOF_GROUPS', '0')}")
env.close()
