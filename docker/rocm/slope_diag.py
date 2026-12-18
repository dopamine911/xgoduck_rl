"""Why do Velocity-Rough episodes end early on one terrain type? Same setup as eval_rough.py (one sub-terrain, fixed
difficulty band, no random pushes, ENVS robots, one 20 s episode), and for every robot whose episode ends before the
time limit: which termination term fired, when, and the robot's state one step before (tilt, trunk height above its
tile origin, horizontal distance from its spawn, position within its tile).
  python docker/rocm/slope_diag.py <checkpoint.pt> [envs=1024] [band=hard|easy] [terrain=pyramid_slope] [slope_lo,slope_hi]
The last argument overrides a slope tile's slope_range (e.g. 0,0: a perfectly flat heightfield, to separate heightfield
contacts from the slope itself).
"""
import math
import os
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Rough-XgoDuck"
ckpt = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
band = {"hard": (0.7, 1.0), "easy": (0.0, 0.3)}[sys.argv[3] if len(sys.argv) > 3 else "hard"]
name = sys.argv[4] if len(sys.argv) > 4 else "pyramid_slope"
agent = load_rl_cfg(TASK)
cfg = deepcopy(load_env_cfg(TASK))
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {name: g.sub_terrains[name]}
g.sub_terrains[name].proportion = 1.0
# FLAT_BOXES=1: stairs / grid with all heights 0.5 mm (same boxes and seams, no steps), to separate box-seam contacts from
# the steps themselves.
if os.environ.get("FLAT_BOXES"):
    st = g.sub_terrains[name]
    for attr in ("step_height_range", "grid_height_range"):
        if hasattr(st, attr):
            setattr(st, attr, (0.0005, 0.0005)); print(f"{name}: {attr} -> 0.5 mm")
if os.environ.get("HF_SCALE"):
    g.sub_terrains[name].horizontal_scale = float(os.environ["HF_SCALE"])
    print(f"{name}: horizontal_scale {g.sub_terrains[name].horizontal_scale}")
if len(sys.argv) > 5:
    g.sub_terrains[name].slope_range = tuple(float(v) for v in sys.argv[5].split(","))
    print(f"{name}: slope_range overridden to {g.sub_terrains[name].slope_range}")
g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 4, 4, band
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
cfg.events.pop("push_robot", None)
# HFIELD_CONTACT=default: MuJoCo's default solref/solimp on heightfield geoms only (the rough-terrain spec_fn softens
# every terrain geom to solref 0.04 / solimp 0.85); boxes keep the softened values.
import os
if os.environ.get("HFIELD_CONTACT") == "default":
    import mujoco as _mj
    _prev = cfg.scene.spec_fn

    def _spec_fn(spec):
        if _prev is not None:
            _prev(spec)
        n = 0
        for geom in spec.body("terrain").geoms:
            if geom.type == _mj.mjtGeom.mjGEOM_HFIELD:
                geom.solref = [0.02, 1.0]; geom.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]; n += 1
        print(f"HFIELD_CONTACT=default on {n} heightfield geoms")

    cfg.scene.spec_fn = _spec_fn
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped; robot = u.scene["robot"]; tm = u.termination_manager
terms = [t for t in tm.active_terms]
print(f"{name} {band}: terminations {terms}; tile size {g.size}, border {g.border_width}")
done_once = torch.zeros(envs, dtype=torch.bool, device="cuda:0")
rows = []
obs = env.get_observations()
spawn = (robot.data.root_link_pos_w[:, :2] - u.scene.env_origins[:, :2]).clone()
with torch.inference_mode():
    for step in range(int(u.max_episode_length)):
        pos = robot.data.root_link_pos_w.clone(); org = u.scene.env_origins.clone()
        cmd = u.command_manager.get_command("twist").clone()
        if step == 0:
            cmd0 = cmd.clone()
        tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
        obs, _, dones, extras = env.step(policy(obs))
        to = extras.get("time_outs", torch.zeros_like(dones)).bool()
        new = dones.bool() & ~to & ~done_once
        for i in new.nonzero().flatten().tolist():
            fired = [t for t in terms if bool(tm.get_term(t)[i])]
            rel = (pos[i, :2] - org[i, :2])
            rows.append(dict(term="+".join(fired) or "?", t=step * u.step_dt, tilt=float(tilt[i]),
                             z=float(pos[i, 2] - org[i, 2]), dist=float((rel - spawn[i]).norm()),
                             edge=float((g.size[0] / 2) - rel.abs().max()),
                             cls=("stand" if float(cmd[i].abs().max()) < 1e-3 else
                                  "turn in place" if float(cmd[i, :2].norm()) < 1e-3 else
                                  "walk+turn" if abs(float(cmd[i, 2])) > 0.2 else "walk")))
        done_once |= dones.bool()
n = len(rows)
print(f"ended early: {n} of {envs} ({n / envs:.1%})")
for term, c in Counter(r["term"] for r in rows).most_common():
    sel = [r for r in rows if r["term"] == term]
    med = lambda k: sorted(r[k] for r in sel)[len(sel) // 2]
    print(f"  {term:<28} {c:4d}  median: time {med('t'):5.1f} s, tilt {med('tilt'):5.1f} deg, z {med('z'):.3f} m, "
          f"moved {med('dist'):.2f} m, {med('edge'):.2f} m from the tile edge")
early = sum(1 for r in rows if r["t"] < 1.0)
print(f"  ended in the first second: {early}; first 5 rows: " + "; ".join(
    f"{r['term']} t={r['t']:.2f} tilt={r['tilt']:.0f} z={r['z']:.3f} moved={r['dist']:.2f} edge={r['edge']:.2f}" for r in rows[:5]))
def cls_of(c):
    return ("stand" if float(c.abs().max()) < 1e-3 else "turn in place" if float(c[:2].norm()) < 1e-3 else
            "walk+turn" if abs(float(c[2])) > 0.2 else "walk")
print("  falls by command at the fall (share of falls):", dict(Counter(r["cls"] for r in rows).most_common()))
print("  commands at step 0, all robots:", dict(Counter(cls_of(cmd0[i]) for i in range(envs)).most_common()))
