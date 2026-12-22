"""Velocity-Rough policy, one terrain type at a time: how often does it fall, and how well does it track commands?

For each sub-terrain of the task (flat, pyramid_stairs, random_grid, pyramid_slope) builds the training env with only
that sub-terrain at a fixed difficulty band, runs ENVS robots for one 20 s episode with the policy and the task's
random velocity commands, and reports: share of robots that fell (episode ended before the time limit), mean
linear-velocity error |cmd_xy - v_xy| (m/s) and mean yaw-rate error (rad/s) while upright.

  python docker/rocm/eval_rough.py <checkpoint.pt> [envs=512] [difficulty=hard|easy|all]
"""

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
band = {"hard": (0.7, 1.0), "easy": (0.0, 0.3), "all": (0.0, 1.0)}[sys.argv[3] if len(sys.argv) > 3 else "hard"]
agent = load_rl_cfg(TASK)
base = load_env_cfg(TASK)
# EVAL_SEED=<n>: fixed seed for the evaluation env (terrain draws, commands, randomisation). Unset: the env's default
# (None: a different draw every evaluation, part of the run-to-run spread).
import os
if os.environ.get("EVAL_SEED"):
    base.seed = int(os.environ["EVAL_SEED"])
    print(f"eval seed {base.seed}")
# EVAL_NO_TURN=1: no turn commands (yaw-rate range 0, heading control off): does a policy fall more because it
# actually carries out the turns it is asked for?
if os.environ.get("EVAL_NO_TURN") and "twist" in base.commands:
    _tw = base.commands["twist"]
    _tw.ranges.ang_vel_z = (-1e-3, 1e-3)  # effectively 0; mjlab's independent commands need a signed range
    if hasattr(_tw, "heading_command"):
        _tw.heading_command = False
        _tw.ranges.heading = None
    for _k in [k for k in base.curriculum if "command" in k]:
        base.curriculum.pop(_k)  # a command curriculum could widen the yaw range again
    print("eval without turn commands")
names = list(base.scene.terrain.terrain_generator.sub_terrains)

for name in names:
    cfg = deepcopy(base)
    g = cfg.scene.terrain.terrain_generator
    g.sub_terrains = {name: g.sub_terrains[name]}
    g.sub_terrains[name].proportion = 1.0
    g.curriculum, g.num_rows, g.num_cols, g.difficulty_range = False, 4, 4, band
    cfg.scene.num_envs = envs
    cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
    if "push_robot" in cfg.events and not os.environ.get("EVAL_PUSH"):
        del cfg.events["push_robot"]  # measure the terrain, not random shoves (EVAL_PUSH=1 keeps training's pushes)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    robot = env.unwrapped.scene["robot"]
    steps = int(env.unwrapped.max_episode_length)
    fell = torch.zeros(envs, dtype=torch.bool, device="cuda:0")
    done_once = torch.zeros(envs, dtype=torch.bool, device="cuda:0")
    lin_err, yaw_err, n = 0.0, 0.0, 0
    # achieved shares in this same rollout (as turn_diag.py: mean of actual / command, sign-aware), only where the
    # command is clearly non-zero: forward |vx_cmd| >= 0.15 m/s, turn |w_cmd| >= 0.5 rad/s
    fs, fn, ts, tn, xyf = 0.0, 0, 0.0, 0, 0.0
    rman = env.unwrapped.reward_manager
    rsum = torch.zeros(len(rman._term_names), device="cuda:0")
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(steps):
            cmd = env.unwrapped.command_manager.get_command("twist")
            obs, _, dones, extras = env.step(policy(obs))
            alive = ~done_once
            v = robot.data.root_link_lin_vel_b[:, :2]
            w = robot.data.root_link_ang_vel_b[:, 2]
            lin_err += float(((cmd[:, :2] - v).norm(dim=1) * alive).sum())
            yaw_err += float(((cmd[:, 2] - w).abs() * alive).sum())
            n += int(alive.sum())
            mf = alive & (cmd[:, 0].abs() >= 0.15)
            fs += float((v[mf, 0] / cmd[mf, 0]).sum()); fn += int(mf.sum())
            mt = alive & (cmd[:, 2].abs() >= 0.5)
            ts += float((w[mt] / cmd[mt, 2]).sum()); tn += int(mt.sum())
            # roll/pitch-rate factor that multiplies the yaw tracking reward (track_angular_velocity_split_std)
            wxy = robot.data.root_link_ang_vel_b[:, :2]
            xyf += float((torch.exp(-(wxy ** 2).sum(dim=1) / 0.5) * alive).sum())
            rsum += (rman._step_reward * alive.unsqueeze(1)).sum(dim=0)
            to = extras.get("time_outs", torch.zeros_like(dones)).bool()
            fell |= dones.bool() & ~to & alive
            done_once |= dones.bool()
    print(f"{name:<15} difficulty {band}: fell {fell.float().mean().item():6.1%} of {envs}, "
          f"linear velocity error {lin_err / max(n, 1):.3f} m/s, yaw-rate error {yaw_err / max(n, 1):.3f} rad/s", flush=True)
    print(f"{name:<15} shares: forward {fs / max(fn, 1):.2f} (|vx_cmd|>=0.15), turn {ts / max(tn, 1):.2f} (|w_cmd|>=0.5), "
          f"yaw-reward roll/pitch factor {xyf / max(n, 1):.2f}", flush=True)
    if os.environ.get("EVAL_REWARDS"):  # mean weighted reward per alive robot-step, per term
        print(f"{name:<15} rewards: " + ", ".join(f"{t} {float(rsum[i]) / max(n, 1):+.3f}"
                                                   for i, t in enumerate(rman._term_names)), flush=True)
    env.close()
    del env, runner, policy
    torch.cuda.empty_cache()
