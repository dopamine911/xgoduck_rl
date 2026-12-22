"""Turn and speed tracking by commanded rate: Velocity-Rough policy on flat ground, ENVS robots, one 20 s episode, eval seed 1,
no random pushes. Bins the commanded yaw rate |w_cmd| and reports, for upright robots: mean |w_cmd - w|, and the achieved
share (mean w / w_cmd, sign-aware). Tells whether a policy cannot turn fast (share drops at high rates) or is sloppy
everywhere.  python docker/rocm/turn_diag.py <checkpoint.pt> [envs=1024]"""
import sys
from copy import deepcopy
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Rough-XgoDuck"
ckpt = sys.argv[1]; envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
agent = load_rl_cfg(TASK); cfg = deepcopy(load_env_cfg(TASK)); g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {"flat": g.sub_terrains["flat"]}; g.sub_terrains["flat"].proportion = 1.0
g.curriculum, g.num_rows, g.num_cols = False, 4, 4
cfg.scene.num_envs = envs; cfg.seed = 1
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
cfg.events.pop("push_robot", None)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
robot = env.unwrapped.scene["robot"]
edges = [0.0, 0.1, 0.5, 1.0, 1.25, 1.6]
vedges = [0.0, 0.05, 0.15, 0.3, 0.45]  # |forward speed command| bins (m/s)
verr = torch.zeros(len(vedges) - 1); vshare = torch.zeros(len(vedges) - 1); vn = torch.zeros(len(vedges) - 1)
err = torch.zeros(len(edges) - 1); share = torch.zeros(len(edges) - 1); n = torch.zeros(len(edges) - 1)
done_once = torch.zeros(envs, dtype=torch.bool, device="cuda:0")
obs = env.get_observations()
with torch.inference_mode():
    for _ in range(int(env.unwrapped.max_episode_length)):
        tw = env.unwrapped.command_manager.get_command("twist").clone(); cmd = tw[:, 2]
        obs, _, dones, _ = env.step(policy(obs))
        w = robot.data.root_link_ang_vel_b[:, 2]
        alive = ~done_once
        a = cmd.abs()
        for i in range(len(edges) - 1):
            m = alive & (a >= edges[i]) & (a < edges[i + 1])
            if m.any():
                err[i] += float((cmd[m] - w[m]).abs().sum()); n[i] += int(m.sum())
                if edges[i] >= 0.1:
                    share[i] += float((w[m] / cmd[m]).sum())
        vx = robot.data.root_link_lin_vel_b[:, 0]; cvx = tw[:, 0]; av = cvx.abs()
        for i in range(len(vedges) - 1):
            m = alive & (av >= vedges[i]) & (av < vedges[i + 1])
            if m.any():
                verr[i] += float((cvx[m] - vx[m]).abs().sum()); vn[i] += int(m.sum())
                if vedges[i] >= 0.05:
                    vshare[i] += float((vx[m] / cvx[m]).sum())
        done_once |= dones.bool()
for i in range(len(vedges) - 1):
    s_ = f"{vshare[i] / vn[i]:.2f}" if vedges[i] >= 0.05 and vn[i] else "  - "
    print(f"|vx_cmd| {vedges[i]:.2f}-{vedges[i+1]:.2f} m/s: {int(vn[i]):7d} robot-steps, mean |error| {verr[i] / max(vn[i], 1):.3f}, achieved share {s_}")
for i in range(len(edges) - 1):
    s = f"{share[i] / n[i]:.2f}" if edges[i] >= 0.1 and n[i] else "  - "
    print(f"|w_cmd| {edges[i]:.2f}-{edges[i+1]:.2f} rad/s: {int(n[i]):7d} robot-steps, mean |error| {err[i] / max(n[i], 1):.3f}, achieved share {s}")
