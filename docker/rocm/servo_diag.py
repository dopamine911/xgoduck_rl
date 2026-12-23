"""What does a policy ask of its servos? Torque and speed per joint, to size replacement servos.

  python docker/rocm/servo_diag.py <checkpoint.pt> [envs=512] [terrain=mix|flat] [steps=1000]
Runs the Velocity-Rough task (hard band 0.7-1.0, training pushes kept: set XGODUCK_PUSH_SCALE / _INTERVAL as in
training) with random commands, and records per actuated joint, over alive robot-steps:
  |torque| (actuator force, N·m) 50 / 95 / 99 / max percentile, share of steps above 80% of the force limit,
  |speed| (rad/s) 50 / 95 / 99 / max, and the largest torque seen at speeds above 50% of the 99th percentile
  (what a servo must deliver while moving fast). Also kgf·cm for comparison with servo sheets (1 N·m = 10.197).
Good: tells which joints need how much; compare with a servo's *rated* (continuous) torque and no-load speed.
"""

import os
import sys
from copy import deepcopy
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Rough-XgoDuck"
ckpt = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 512
terrain = sys.argv[3] if len(sys.argv) > 3 else "mix"
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1000

agent = load_rl_cfg(TASK)
cfg = load_env_cfg(TASK)
cfg.seed = int(os.environ.get("EVAL_SEED", "1"))
g = cfg.scene.terrain.terrain_generator
if terrain == "flat":
    g.sub_terrains = {"flat": g.sub_terrains["flat"]}
    g.sub_terrains["flat"].proportion = 1.0
else:  # stairs + rough grid + slopes, equal shares
    g.sub_terrains = {k: g.sub_terrains[k] for k in ("pyramid_stairs", "random_grid", "pyramid_slope")}
    for k in g.sub_terrains:
        g.sub_terrains[k].proportion = 1.0 / 3
g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 4, 6, (0.7, 1.0)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
robot = env.unwrapped.scene["robot"]

names = list(getattr(robot, "actuator_names", []) or [])
tau0 = robot.data.actuator_force
print(f"actuators {tau0.shape[1]}: {names}", flush=True)
# joint velocity of each actuated joint: actuators drive joints of the same name
jn = list(robot.joint_names)
jidx = [jn.index(n) for n in names] if names and all(n in jn for n in names) else None
if jidx is None:
    raise SystemExit(f"cannot map actuators to joints; joints: {jn}")
lim = None
try:
    import numpy as np  # noqa: F401
    m = env.unwrapped.sim.mj_model
    ids = [m.actuator(n if n in [m.actuator(i).name for i in range(m.nu)] else f"robot/{n}").id for n in names]
    lim = torch.tensor([float(max(abs(m.actuator_forcerange[i][0]), abs(m.actuator_forcerange[i][1])))
                        if m.actuator_forcelimited[i] else float("nan") for i in ids])
except Exception as e:  # noqa: BLE001
    print(f"force limit not read from the model ({e}); share-above-limit left out")

taus, vels = [], []
done_once = torch.zeros(envs, dtype=torch.bool, device="cuda:0")
obs = env.get_observations()
with torch.inference_mode():
    for t in range(steps):
        obs, _, dones, extras = env.step(policy(obs))
        alive = ~done_once
        if t >= 50:  # skip the settling start
            taus.append(robot.data.actuator_force[alive].abs().cpu())
            vels.append(robot.data.joint_vel[alive][:, jidx].abs().cpu())
        done_once |= dones.bool()
tau = torch.cat(taus); vel = torch.cat(vels)
print(f"{tau.shape[0]} robot-steps, terrain {terrain}, push scale {os.environ.get('XGODUCK_PUSH_SCALE', '1')}, "
      f"interval {os.environ.get('XGODUCK_PUSH_INTERVAL', '2,5')}; robots fell/ended: {int(done_once.sum())} of {envs}")
q = torch.tensor([0.5, 0.95, 0.99])
print(f"{'joint':<20} {'torque N·m p50 / p95 / p99 / max':>34} {'p99 kgf·cm':>11} {'>80% lim':>9} "
      f"{'speed rad/s p50 / p95 / p99 / max':>34} {'tau@fast p99':>12}")
for i, n in enumerate(names):
    tq = torch.quantile(tau[:, i].float(), q).tolist(); vq = torch.quantile(vel[:, i].float(), q).tolist()
    fast = vel[:, i] > 0.5 * vq[2]
    tf = float(torch.quantile(tau[fast, i].float(), 0.99)) if fast.any() else float("nan")
    above = f"{float((tau[:, i] > 0.8 * lim[i]).float().mean()):8.1%}" if lim is not None and not torch.isnan(lim[i]) else "     n/a"
    print(f"{n:<20} {tq[0]:7.3f} / {tq[1]:6.3f} / {tq[2]:6.3f} / {float(tau[:, i].max()):6.3f} {tq[2] * 10.197:11.2f} "
          f"{above} {vq[0]:7.2f} / {vq[1]:6.2f} / {vq[2]:6.2f} / {float(vel[:, i].max()):6.2f} {tf:12.3f}")
if lim is not None:
    print("force limits (N·m):", {n: round(float(lim[i]), 3) for i, n in enumerate(names)})
