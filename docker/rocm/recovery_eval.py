"""Fall recovery the way the duck runtime does it: a walking ONNX policy, shoves that knock it over, the runtime's
fall / stand rules switching to a get-up ONNX policy and back.

  python docker/rocm/recovery_eval.py <walk.onnx> <getup.onnx> [envs=512] [terrain=flat|pyramid_stairs|random_grid|pyramid_slope] [seconds=40]

Rules from LuwuDynamics/xgoduck_runtime_arduino 0.3.10 python/recovery.py: walk -> get-up when |pitch| > 55 deg or
|roll| > 35 deg for 0.15 s; get-up -> walk when the tilt from vertical stays below 15 deg for 1.0 s. Both policies run
with the runtime's processing (as sim2sim_eval.py RT=1: runtime home pose DEFAULT_DEG for both, action smoothing
0.35 legs / 0.45 head with each policy's own filter and raw last action, gyro and joint-speed smoothing). The get-up
policy gets zero twist and head commands; the walker gets the task's random commands (head command zero).
Every SHOVE_PERIOD s (default 8; first at 2 s, none in the last 10 s) robots that are walking get a shove: horizontal velocity
SHOVE_V m/s (default 1.5) in a random direction plus a roll / pitch rate of SHOVE_W rad/s (default 8, random axis and
sign). No episode-ending fall rule (robots may lie and recover); hard band (difficulty 0.7-1.0) for rough terrain.
ROBOT=full (default) uses the get-up tasks' robot model (get_standup_spec: every link collides with the ground, from
Mjlab-VelStand-Flat-XgoDuck); ROBOT=walk keeps the walking model, where only feet, trunk and head touch the ground (a
get-up policy cannot push on its legs there). SHOVE_PERIOD=1000 measures walking alone.
Reports: shoves, falls detected (switches to get-up), recoveries (back to walk), the time from the switch to get-up to
the switch back (p50 / p90), robots still in get-up at the end, and get-ups longer than 10 s.
"""

import math
import os
import sys
from copy import deepcopy

import onnx
import torch
from onnx import numpy_helper

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

DEV = "cuda:0"
TASK = "Mjlab-Velocity-Rough-XgoDuck"
walk_path, getup_path = sys.argv[1], sys.argv[2]
envs = int(sys.argv[3]) if len(sys.argv) > 3 else 512
terrain = sys.argv[4] if len(sys.argv) > 4 else "flat"
seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 40.0
SHOVE_PERIOD = float(os.environ.get("SHOVE_PERIOD", "8"))
SHOVE_V = float(os.environ.get("SHOVE_V", "1.5"))
SHOVE_W = float(os.environ.get("SHOVE_W", "8"))


def load_mlp(path):
    m = onnx.load(path)
    init = {i.name: torch.tensor(numpy_helper.to_array(i).copy()) for i in m.graph.initializer}
    layers, mean, std = [], None, None
    for n in m.graph.node:
        if n.op_type == "Sub":
            mean = init[n.input[1]].float().to(DEV)
        elif n.op_type == "Div":
            std = init[n.input[1]].float().to(DEV)
        elif n.op_type == "Gemm":
            tb = next((a.i for a in n.attribute if a.name == "transB"), 0)
            W, b = init[n.input[1]], init[n.input[2]]
            layers.append(((W if tb else W.T).float().to(DEV), b.float().to(DEV)))
        elif n.op_type != "Elu":
            raise SystemExit(f"unexpected ONNX op {n.op_type} in {path}")
    meta = {p.key: p.value for p in m.metadata_props}

    def f(x):
        x = (x - mean) / std
        for i, (W, b) in enumerate(layers):
            x = x @ W.T + b
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
        return x
    return f, meta


walk, wmeta = load_mlp(walk_path)
getup, gmeta = load_mlp(getup_path)
for k in ("joint_names", "observation_names"):
    assert wmeta.get(k) == gmeta.get(k), f"{k} differ between the two policies"
home_env = torch.tensor([float(v) for v in wmeta["default_joint_pos"].split(",")], device=DEV)
home_rt = torch.deg2rad(torch.tensor([0.0, -5.0, -22.0, -2.0, 20.0, 20.0, 20.0, 0.0, 0.0,
                                      0.0, 5.0, 22.0, 2.0, -20.0], device=DEV))
delta = home_rt - home_env
alpha = torch.tensor([0.35] * 5 + [0.45] * 4 + [0.35] * 5, device=DEV)

cfg = load_env_cfg(TASK)
cfg.seed = int(os.environ.get("EVAL_SEED", "1"))
if os.environ.get("ROBOT", "full") == "full":
    full = load_env_cfg("Mjlab-VelStand-Flat-XgoDuck").scene.entities["robot"]
    cfg.scene.entities["robot"] = deepcopy(full)
print(f"robot model: {getattr(cfg.scene.entities['robot'].spec_fn, '__name__', '?')}", flush=True)
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {terrain: g.sub_terrains[terrain]}
g.sub_terrains[terrain].proportion = 1.0
g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 4, 4, (0.7, 1.0)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
cfg.events.pop("push_robot", None)
cfg.episode_length_s = seconds + 5.0
for k in [k for k in cfg.terminations if k != "time_out"]:
    cfg.terminations.pop(k)
cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
cfg.commands["head_pose"].zero_command_prob = 1.0
for k in [k for k in cfg.curriculum if "head_pose" in k]:
    cfg.curriculum.pop(k)
agent = load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV), clip_actions=agent.clip_actions)
robot = env.unwrapped.scene["robot"]
dt = env.unwrapped.step_dt
obs = env.get_observations()

phase_getup = torch.zeros(envs, dtype=torch.bool, device=DEV)
fall_t = torch.zeros(envs, device=DEV)
stand_t = torch.zeros(envs, device=DEV)
getup_start = torch.zeros(envs, device=DEV)
filt = {"w": torch.zeros(envs, 14, device=DEV), "g": torch.zeros(envs, 14, device=DEV)}
prev = {"w": torch.zeros(envs, 14, device=DEV), "g": torch.zeros(envs, 14, device=DEV)}
gyro_f, vel_f = None, None
shoves = falls = recov = 0
durations = []
t = 0.0
next_shove = 2.0
steps = int(seconds / dt)
with torch.inference_mode():
    for _ in range(steps):
        x = (obs["actor"] if hasattr(obs, "keys") else obs).clone()
        x[:, 6:20] -= delta
        gyro_f = x[:, 0:3].clone() if gyro_f is None else 0.25 * gyro_f + 0.75 * x[:, 0:3]
        vel_f = x[:, 20:34].clone() if vel_f is None else 0.16 * vel_f + 0.84 * x[:, 20:34]
        x[:, 0:3], x[:, 20:34] = gyro_f, vel_f
        xw, xg = x.clone(), x.clone()
        xw[:, 34:48] = prev["w"]
        xg[:, 34:48] = prev["g"]
        xg[:, 48:61] = 0.0  # get-up: zero twist, head and body commands
        aw, ag = walk(xw), getup(xg)
        prev["w"] = torch.where(phase_getup.unsqueeze(1), prev["w"], aw)
        prev["g"] = torch.where(phase_getup.unsqueeze(1), ag, prev["g"])
        filt["w"] = torch.where(phase_getup.unsqueeze(1), filt["w"], alpha * filt["w"] + (1 - alpha) * aw)
        filt["g"] = torch.where(phase_getup.unsqueeze(1), alpha * filt["g"] + (1 - alpha) * ag, filt["g"])
        sent = torch.where(phase_getup.unsqueeze(1), filt["g"], filt["w"]) + delta
        obs, _, dones, _ = env.step(sent)
        t += dt
        # runtime recovery rules on the true gravity direction in the body frame
        gb = robot.data.projected_gravity_b
        gx, gy, gz = gb[:, 0], gb[:, 1], gb[:, 2]
        pitch = torch.rad2deg(torch.atan2(gx, -gz))
        roll = torch.rad2deg(torch.atan2(-gy, -gz))
        tilt = torch.rad2deg(torch.acos((-gz / gb.norm(dim=1)).clamp(-1, 1)))
        over = (pitch.abs() > 55.0) | (roll.abs() > 35.0)
        fall_t = torch.where(~phase_getup & over, fall_t + dt, torch.zeros_like(fall_t))
        to_getup = ~phase_getup & (fall_t >= 0.15 - 1e-6)
        stand_t = torch.where(phase_getup & (tilt < 15.0), stand_t + dt, torch.zeros_like(stand_t))
        to_walk = phase_getup & (stand_t >= 1.0 - 1e-6)
        if to_getup.any():
            falls += int(to_getup.sum())
            getup_start[to_getup] = t
            filt["g"][to_getup] = 0.0
            prev["g"][to_getup] = 0.0
        if to_walk.any():
            recov += int(to_walk.sum())
            durations += (t - getup_start[to_walk]).tolist()
            filt["w"][to_walk] = 0.0
            prev["w"][to_walk] = 0.0
        phase_getup = (phase_getup | to_getup) & ~to_walk
        if t >= next_shove and t <= seconds - 10.0:  # every fall gets at least 10 s to recover
            ids = (~phase_getup).nonzero().flatten()
            if ids.numel():
                v = robot.data.root_link_vel_w[ids].clone()
                ang = torch.rand(ids.numel(), device=DEV) * 2 * math.pi
                v[:, 0] += SHOVE_V * torch.cos(ang)
                v[:, 1] += SHOVE_V * torch.sin(ang)
                axis = torch.randint(3, 5, (ids.numel(),), device=DEV)
                sign = torch.where(torch.rand(ids.numel(), device=DEV) < 0.5, -1.0, 1.0)
                v[torch.arange(ids.numel(), device=DEV), axis] += SHOVE_W * sign
                robot.write_root_link_velocity_to_sim(v, env_ids=ids)
                shoves += int(ids.numel())
            next_shove += SHOVE_PERIOD
still = int(phase_getup.sum())
long_ = sum(1 for d in durations if d > 10.0) + int(((t - getup_start) > 10.0)[phase_getup].sum())
d = torch.tensor(durations) if durations else torch.tensor([float("nan")])
q = torch.quantile(d, torch.tensor([0.5, 0.9])).tolist() if durations else [float("nan")] * 2
print(f"{terrain}: {shoves} shoves, {falls} falls detected, {recov} recoveries; get-up to walking p50 {q[0]:.2f} s, "
      f"p90 {q[1]:.2f} s; still in get-up at the end {still} of {envs}; get-ups longer than 10 s {long_}", flush=True)
