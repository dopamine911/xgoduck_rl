"""Check the per-robot terrain curriculum moves robots: runs a trained Rough policy in XGODUCK_ROUGH_TERRAIN=curriculum
mode for a few episodes and prints the terrain levels (mean, per type) and the promoted/demoted shares at each reset wave.

  XGODUCK_ROUGH_TERRAIN=curriculum python docker/rocm/curriculum_check.py <checkpoint.pt> [envs=256] [episodes=2]
"""
import sys
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Rough-XgoDuck"
ckpt = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 2
cfg = load_env_cfg(TASK)
assert cfg.scene.terrain.terrain_generator.curriculum, "set XGODUCK_ROUGH_TERRAIN=curriculum or curriculum-mixed"
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
agent = load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
terrain = env.unwrapped.scene.terrain
names = list(cfg.scene.terrain.terrain_generator.sub_terrains)


def levels():
    lv = terrain.terrain_levels.float()
    per = {n: round(float(lv[terrain.terrain_types == i].mean()), 2) for i, n in enumerate(names)}
    return f"mean {float(lv.mean()):.2f}, max {int(lv.max())}, {per}"


print("start:", levels())
types0 = terrain.terrain_types.clone()
obs = env.get_observations()
steps = int(env.unwrapped.max_episode_length) * episodes
with torch.inference_mode():
    for t in range(steps):
        obs, _, dones, extras = env.step(policy(obs))
        if (t + 1) % int(env.unwrapped.max_episode_length) == 0:
            log = extras.get("log", {})
            pm = {k.split("/")[-1]: round(float(v), 3) for k, v in log.items() if "terrain_levels" in k and k.split("/")[-1] in ("promoted", "demoted")}
            changed = float((terrain.terrain_types != types0).float().mean())
            print(f"after episode {(t + 1) // int(env.unwrapped.max_episode_length)}: {levels()} {pm}, type changed since start {changed:.0%}", flush=True)
