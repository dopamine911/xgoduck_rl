"""Settled trunk height of a robot lying down, per lying side, in a VelStand env: spawn every robot lying (random yaw,
face-down / face-up / side), drop it from 0.15 m, hold HOME for 2 s, then group by which body axis points down.
Used to retarget VelStand's prone spawn band (prone_z_min/max) from MicroDuck to XgoDuck by the measured difference.
  python docker/rocm/velstand_spawn_heights.py [task ...]"""
import sys

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp

for task in sys.argv[1:] or ["Mjlab-VelStand-Flat-MicroDuck", "Mjlab-VelStand-Flat-XgoDuck"]:
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 384
    cfg.episode_length_s = 60.0
    for name in list(cfg.events):
        if "push" in name:
            cfg.events.pop(name)
    for name in list(cfg.curriculum):
        if "push" in name:
            cfg.curriculum.pop(name)
    for name in list(cfg.terminations):
        if name != "time_out":
            cfg.terminations.pop(name)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    ids = torch.arange(env.num_envs, device=env.device)
    mdp.maybe_set_random_prone_orientation(env, ids, prone_prob=1.0, face_down_prob=0.5, side_prob=0.34,
                                           prone_z_min=0.15, prone_z_max=0.15)
    robot = env.scene["robot"]
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for _ in range(int(2.0 / env.step_dt)):
        env.step(act)
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    g = robot.data.projected_gravity_b
    axis = g.abs().argmax(dim=1)
    sign = torch.sign(g[torch.arange(len(g)), axis])
    print(f"== {task}: trunk z after 2 s lying, by the body axis that points down (gravity in the body frame)")
    for a, an in enumerate("xyz"):
        for s, sn in ((-1, "-"), (1, "+")):
            m = (axis == a) & (sign == s)
            if int(m.sum()) >= 5:
                v = z[m]
                print(f"   gravity along {sn}{an}: {int(m.sum()):3d} robots, z mean {v.mean():.4f}  min {v.min():.4f}  max {v.max():.4f}")
    print(f"   all: z mean {z.mean():.4f}  min {z.min():.4f}  max {z.max():.4f}")
    env.close()
