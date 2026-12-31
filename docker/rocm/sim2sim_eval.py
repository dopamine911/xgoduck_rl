"""Sim-to-sim: run an exported ONNX walking policy the way the real duck's runtime runs it.

  python docker/rocm/sim2sim_eval.py <policy.onnx> [envs=256] [band=hard|easy] [steps=episode]
The ONNX file itself is evaluated (its weights are loaded into a batched torch copy; checked against onnxruntime
on the first step). Processing of LuwuDynamics/xgoduck_runtime_arduino (python/rl_core.py, policy.py, 0.3.10)
can be switched on piece by piece:
  RT_FILTER=1  action smoothing: sent = a*filt + (1-a)*action, a = 0.35 legs / 0.45 head; the policy's
               last-action input stays the raw action (runtime prev_action).
  RT_HOME=1    runtime walking home pose (DEFAULT_DEG: knee -/+2 deg, ankle +/-20 deg) instead of the model's
               default_joint_pos (knee -/+0.29, ankle +/-22): targets = runtime home + action, joint inputs
               relative to the runtime home. The runtime loads the walk policy without use_model_home.
  RT_SENSE=1   sensor smoothing at the 50 Hz policy rate: gyro EMA 0.5 and joint-speed EMA 0.4 per 10 ms
               feedback sample (two samples per policy step). Gravity filter not modelled.
  RT=1         all three.
EVAL_PUSH=1 keeps training pushes, EVAL_SEED as eval_rough. DEVICE=cpu runs without a GPU (slow).
Stress tests (physics deliberately off from training):
  PERTURB_VIN=<V>       fixed battery voltage (training samples 7.4-8.0 V, never below 7.0 V under load; a 2S
                        Li-ion pack runs 8.4 -> ~6.4 V); sag under load kept, floor lowered to V - 1.
  PERTURB_FRICTION=<mu> fixed foot friction (training 0.2-0.8).
  PERTURB_DELAY=<n>     extra action delay of n policy steps (20 ms each), on top of the servo model's 1.5 ms.
  PERTURB_LAG=<n>       fixed command delay of n physics steps (5 ms each) at the actuator (mjlab delay buffer).
  PERTURB_MASS=<s>      trunk mass x s (training +-5%; pseudo_inertia alpha = ln(s) / 2, inertia scaled with it).
  PERTURB_COM="x,y,z"   fixed trunk centre-of-mass offset in m (through the per-reset randomize_com, its curriculum off;
                        training reaches +-1.5 cm through that curriculum; the startup base_com selects no body).
  PERTURB_JFRIC=<s>     servo friction x s (training 0.9-1.3).
  PERTURB_ARMATURE=<s>  servo armature x s (training 0.9-1.1).
  PERTURB_KP=<kp>       servo firmware position gain (training fixed at 5; not randomised).
EVAL_REWARDS=1 also prints each training reward term's mean per alive robot-step (the env's reward config, so set the
training switches, e.g. XGODUCK_YAW_ONLY=1); EVAL_TERRAINS=flat,... limits the terrain types.
Fixed commands (the movements the duck's runtime actually sends):
  FIXED_TWIST="vx,vy,wz"  every robot gets this command for the whole episode (no resampling, no standing envs, no
                          heading control, head-pose command zero, command curricula off). Reported per terrain:
                          achieved share of each non-zero component (mean actual / command over alive steps) and the
                          drift on zero components (mean actual, m/s or rad/s).
Reports, per terrain (difficulty band), share of robots that fell and the walking / turning shares.
"""

import math
import os
import sys
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import onnx
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Velocity-Rough-XgoDuck"
path = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
band = {"hard": (0.7, 1.0), "easy": (0.0, 0.3)}[sys.argv[3] if len(sys.argv) > 3 else "hard"]
steps_arg = int(sys.argv[4]) if len(sys.argv) > 4 else None
dev = os.environ.get("DEVICE", "cuda:0")
ALL = os.environ.get("RT") == "1"
FILT, HOME, SENSE = (ALL or os.environ.get(k) == "1" for k in ("RT_FILTER", "RT_HOME", "RT_SENSE"))
print(f"policy {os.path.basename(path)}; runtime processing: filter={FILT} home={HOME} sense={SENSE}; "
      f"pushes={'on' if os.environ.get('EVAL_PUSH') else 'off'}", flush=True)

# --- ONNX MLP as batched torch ------------------------------------------------------------------------------
m = onnx.load(path)
init = {i.name: torch.tensor(onnx.numpy_helper.to_array(i).copy()) for i in m.graph.initializer}
meta = {p.key: p.value for p in m.metadata_props}
layers = []
for n in m.graph.node:
    if n.op_type == "Sub":
        mean = init[n.input[1]]
    elif n.op_type == "Div":
        std = init[n.input[1]]
    elif n.op_type == "Gemm":
        tb = next((a.i for a in n.attribute if a.name == "transB"), 0)
        W, b = init[n.input[1]], init[n.input[2]]
        layers.append(("gemm", (W if tb else W.T).float().to(dev), b.float().to(dev)))
    elif n.op_type == "Elu":
        layers.append(("elu", None, None))
    else:
        raise SystemExit(f"unexpected ONNX op {n.op_type}")
mean, std = mean.float().to(dev), std.float().to(dev)


def mlp(x):
    x = (x - mean) / std
    for kind, W, b in layers:
        x = torch.nn.functional.elu(x) if kind == "elu" else x @ W.T + b
    return x


home_model = torch.tensor([float(v) for v in meta["default_joint_pos"].split(",")], device=dev)
# runtime DEFAULT_DEG in policy order (POLICY_IDS 10-14, 30-33, 20-24), rl_core.py 0.3.10
home_rt = torch.deg2rad(torch.tensor([0.0, -5.0, -22.0, -2.0, 20.0, 20.0, 20.0, 0.0, 0.0,
                                      0.0, 5.0, 22.0, 2.0, -20.0], device=dev))
delta = (home_rt - home_model) if HOME else torch.zeros(14, device=dev)
alpha = torch.tensor([0.35] * 5 + [0.45] * 4 + [0.35] * 5, device=dev)
print("home offset used (deg):", [round(float(v), 2) for v in torch.rad2deg(delta)], flush=True)

agent = load_rl_cfg(TASK)
base = load_env_cfg(TASK)
if os.environ.get("EVAL_SEED"):
    base.seed = int(os.environ["EVAL_SEED"])
if os.environ.get("PERTURB_VIN"):
    v = float(os.environ["PERTURB_VIN"])
    for a in base.scene.entities["robot"].articulation.actuators:
        a.vin_range, a.vin_min = (v, v), v - 1.0
if os.environ.get("PERTURB_FRICTION"):
    mu = float(os.environ["PERTURB_FRICTION"])
    base.events["foot_friction"].params["ranges"] = (mu, mu)
if os.environ.get("PERTURB_LAG"):  # fixed command delay in physics steps (5 ms), mjlab actuator delay
    for a in base.scene.entities["robot"].articulation.actuators:
        a.delay_min_lag = a.delay_max_lag = int(os.environ["PERTURB_LAG"])
if os.environ.get("PERTURB_MASS"):
    a_ = math.log(float(os.environ["PERTURB_MASS"])) / 2.0
    base.events["randomize_mass_inertia"].params["alpha_range"] = (a_, a_)
if os.environ.get("PERTURB_COM"):
    cx, cy, cz = (float(v) for v in os.environ["PERTURB_COM"].split(","))
    # the per-reset randomize_com (trunk) sets the offset (the startup base_com selects no body); its curriculum
    # (com_range) would overwrite the range during the evaluation, so it is switched off here
    base.events["randomize_com"].params["ranges"] = {0: (cx, cx), 1: (cy, cy), 2: (cz, cz)}
    base.curriculum.pop("com_range", None)
if os.environ.get("PERTURB_JFRIC"):
    f_ = float(os.environ["PERTURB_JFRIC"])
    base.events["randomize_joint_friction"].params["scale_range"] = (f_, f_)
if os.environ.get("PERTURB_ARMATURE"):
    f_ = float(os.environ["PERTURB_ARMATURE"])
    base.events["randomize_armature"].params["ranges"] = (f_, f_)
if os.environ.get("PERTURB_KP"):
    for a in base.scene.entities["robot"].articulation.actuators:
        a.kp_fw = float(os.environ["PERTURB_KP"])
print("physics stress: " + ", ".join(f"{k}={os.environ[k]}" for k in ("PERTURB_MASS", "PERTURB_COM", "PERTURB_JFRIC",
                                                                       "PERTURB_ARMATURE", "PERTURB_KP") if os.environ.get(k)), flush=True)
DELAY = int(os.environ.get("PERTURB_DELAY", "0"))
print(f"stress: vin={os.environ.get('PERTURB_VIN', 'training')} friction={os.environ.get('PERTURB_FRICTION', 'training')} "
      f"delay={DELAY} steps lag={os.environ.get('PERTURB_LAG', '0')} x 5 ms", flush=True)
FIXED = [float(v) for v in os.environ["FIXED_TWIST"].split(",")] if os.environ.get("FIXED_TWIST") else None
if FIXED:
    tw = base.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.lin_vel_y = (FIXED[0], FIXED[0]), (FIXED[1], FIXED[1])
    tw.ranges.ang_vel_z = (FIXED[2], FIXED[2])
    for attr in ("rel_standing_envs", "rel_forward_envs", "rel_turn_in_place_envs", "rel_backward_envs",
                 "rel_heading_envs", "rel_world_envs", "independent_command_fraction"):
        if hasattr(tw, attr):
            setattr(tw, attr, 0.0)
    if hasattr(tw, "heading_command"):
        tw.heading_command, tw.ranges.heading = False, None
    tw.resampling_time_range = (1000.0, 1000.0)
    if "head_pose" in base.commands:
        base.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        base.commands["head_pose"].zero_command_prob = 1.0
    for k in [k for k in base.curriculum if "command" in k or "head_pose" in k or "standing" in k]:
        base.curriculum.pop(k)
    print(f"fixed twist vx={FIXED[0]} vy={FIXED[1]} wz={FIXED[2]}", flush=True)
names = list(base.scene.terrain.terrain_generator.sub_terrains)
if os.environ.get("EVAL_TERRAINS"):
    names = [n for n in names if n in os.environ["EVAL_TERRAINS"].split(",")]
checked = False
total = 0.0
for name in names:
    cfg = deepcopy(base)
    g = cfg.scene.terrain.terrain_generator
    g.sub_terrains = {name: g.sub_terrains[name]}
    g.sub_terrains[name].proportion = 1.0
    g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 4, 4, band
    cfg.scene.num_envs = envs
    cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
    if "push_robot" in cfg.events and not os.environ.get("EVAL_PUSH"):
        del cfg.events["push_robot"]
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=agent.clip_actions)
    robot = env.unwrapped.scene["robot"]
    steps = steps_arg or int(env.unwrapped.max_episode_length)
    fell = torch.zeros(envs, dtype=torch.bool, device=dev)
    done_once = torch.zeros(envs, dtype=torch.bool, device=dev)
    fs, fn, ts, tn = 0.0, 0, 0.0, 0
    acc = torch.zeros(3, device=dev)  # summed actual vx, vy, wz over alive robot-steps (fixed-twist mode)
    na = 0
    rman = env.unwrapped.reward_manager
    rsum = torch.zeros(len(rman._term_names), device=dev)
    nr = 0
    filt = torch.zeros(envs, 14, device=dev)
    raw_prev = torch.zeros(envs, 14, device=dev)
    gyro_f = None
    vel_f = None
    queue = [home_model.new_zeros(envs, 14) + delta for _ in range(DELAY)]
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(steps):
            x = (obs["actor"] if hasattr(obs, "keys") else obs).clone()
            if x.shape[1] != 61:
                raise SystemExit(f"actor observation has {x.shape[1]} values, expected 61")
            # what the runtime would feed: joint angles relative to its home, smoothed sensors, raw last action
            x[:, 6:20] -= delta
            if SENSE:
                gyro_f = x[:, 0:3].clone() if gyro_f is None else 0.25 * gyro_f + 0.75 * x[:, 0:3]
                vel_f = x[:, 20:34].clone() if vel_f is None else 0.16 * vel_f + 0.84 * x[:, 20:34]
                x[:, 0:3], x[:, 20:34] = gyro_f, vel_f
            x[:, 34:48] = raw_prev
            a = mlp(x)
            if not checked:  # the torch copy must match onnxruntime on the same input
                import onnxruntime as ort
                sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                ref = sess.run(None, {sess.get_inputs()[0].name: x[:1].cpu().numpy().astype(np.float32)})[0]
                print(f"torch vs onnxruntime max diff {float(np.abs(ref - a[:1].cpu().numpy()).max()):.2e}", flush=True)
                checked = True
            raw_prev = a.clone()
            filt = alpha * filt + (1 - alpha) * a if FILT else a
            cmd = env.unwrapped.command_manager.get_command("twist")
            sent = filt + delta
            if DELAY:
                queue.append(sent.clone())
                sent = queue.pop(0)
            obs, _, dones, extras = env.step(sent)
            d = dones.bool()
            # a reset robot starts with empty filters, as the runtime does after reset_action_filter()
            filt[d], raw_prev[d] = 0.0, 0.0
            for q_ in queue:
                q_[d] = delta
            if gyro_f is not None:
                gyro_f[d], vel_f[d] = 0.0, 0.0
            alive = ~done_once
            v = robot.data.root_link_lin_vel_b[:, 0]
            w = robot.data.root_link_ang_vel_b[:, 2]
            rsum += (rman._step_reward * alive.unsqueeze(1)).sum(dim=0)
            nr += int(alive.sum())
            if FIXED:
                act = torch.stack([robot.data.root_link_lin_vel_b[:, 0], robot.data.root_link_lin_vel_b[:, 1], w], 1)
                acc += (act * alive.unsqueeze(1)).sum(0); na += int(alive.sum())
            mf = alive & (cmd[:, 0].abs() >= 0.15)
            fs += float((v[mf] / cmd[mf, 0]).sum()); fn += int(mf.sum())
            mt = alive & (cmd[:, 2].abs() >= 0.5)
            ts += float((w[mt] / cmd[mt, 2]).sum()); tn += int(mt.sum())
            to = extras.get("time_outs", torch.zeros_like(dones)).bool()
            fell |= d & ~to & alive
            done_once |= d
    f = fell.float().mean().item()
    if name != "flat":
        total += 100 * f
    print(f"{name:<15} difficulty {band}: fell {f:6.1%} of {envs}, walk share {fs / max(fn, 1):.2f}, "
          f"turn share {ts / max(tn, 1):.2f}", flush=True)
    if os.environ.get("EVAL_REWARDS"):
        per = {t: float(rsum[i]) / max(nr, 1) for i, t in enumerate(rman._term_names)}
        print(f"{name:<15} rewards: total {sum(per.values()):+.3f} | " + ", ".join(
            f"{t} {v:+.3f}" for t, v in per.items() if abs(v) >= 0.005), flush=True)
    if FIXED:
        achieved = (acc / max(na, 1)).tolist()
        parts = []
        for label, c, a in zip(("vx", "vy", "wz"), FIXED, achieved):
            parts.append(f"{label} {a / c:.2f} of {c:+g}" if c else f"{label} drift {a:+.3f}")
        print(f"{name:<15} fixed: " + ", ".join(parts), flush=True)
    env.close()
    del env
print(f"total falls stairs+grid+slope: {total:.1f}")
