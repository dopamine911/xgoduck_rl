"""Do XgoDuck VelStand's teachers work in VelStand's env? 512 robots each, ONNX actors (normalizer included).
  walk anchor: 20 s walking, head commands within what it was trained on (±1.40 yaw), body commands at the walk's
    tiny "alive" ranges (VelStand routes larger standing body commands away from the anchor); in VelStand's env and in
    its own Velocity-Flat env. Falls (tilt > 40° at any time) and mean xy speed-tracking error.
  stand teacher: every robot spawned lying as VelStand spawns them (face-down / side, no drop, no freeze), inputs as BC
    feeds it (twist and head command zeroed); share up (tilt < 25° and trunk z > VelStand's recovered height) after
    8 s, and time to first up.
  python docker/rocm/velstand_teacher_rollout.py <walk.onnx> <stand.onnx>"""
import importlib.util
import math
import sys

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

spec = importlib.util.spec_from_file_location("pdg", "scripts/pickup_datagen.py")
pdg = importlib.util.module_from_spec(spec); spec.loader.exec_module(pdg)
WALK, STAND = sys.argv[1], sys.argv[2]
N, DEV = 512, "cuda:0"
HEAD = ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))


def make(task, prone):
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = N
    cfg.episode_length_s = 60.0
    for k in [k for k in cfg.terminations if k != "time_out"]:
        cfg.terminations.pop(k)
    for k in ("topple_push", ):
        cfg.events.pop(k, None)
    for k in [k for k in cfg.curriculum if k in ("prone_init_prob", "topple_push_range", "fell_over_disable", "head_pose_range", "body_pose_range")]:
        cfg.curriculum.pop(k)
    cfg.commands["head_pose"].ranges = HEAD
    if "body_pose" in cfg.commands:
        bp = cfg.commands["body_pose"]
        bp.ranges = ((-0.002, 0.002), (-0.002, 0.002), (-0.002, 0.002), (-0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02))
    if "random_prone_init" in cfg.events:
        cfg.events["random_prone_init"].params["prone_prob"] = 1.0 if prone else 0.0
    return ManagerBasedRlEnv(cfg=cfg, device=DEV)


def walk(task):
    env = make(task, prone=False)
    pol = pdg.OnnxMLP(WALK, DEV)
    obs, _ = env.reset()
    robot = env.scene["robot"]; tw = env.command_manager.get_term("twist")
    fell = torch.zeros(N, dtype=torch.bool, device=DEV); err = torch.zeros(N, device=DEV); n = 0
    for _ in range(int(20.0 / env.step_dt)):
        obs, *_ = env.step(pol(obs["actor"]))
        cos_tilt = -robot.data.projected_gravity_b[:, 2]
        fell |= cos_tilt < math.cos(math.radians(40))
        e = (tw.command[:, :2] - robot.data.root_link_lin_vel_b[:, :2]).norm(dim=1)
        err += torch.where(fell, torch.zeros_like(e), e); n += 1
    up = (~fell).sum().clamp(min=1)
    print(f"walk anchor in {task}: fell {fell.float().mean():.1%} of {N} in 20 s; xy tracking error while up {float(err.sum() / up / n):.3f} m/s")
    env.close()


def stand(task):
    env = make(task, prone=True)
    pol = pdg.OnnxMLP(STAND, DEV)
    up_z = env.cfg.rewards["recovery_success"].params["up_z"] if "recovery_success" in env.cfg.rewards else 0.113
    obs, _ = env.reset()
    robot = env.scene["robot"]
    z0 = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    cos0 = -robot.data.projected_gravity_b[:, 2]
    first = torch.full((N,), float("nan"), device=DEV)
    t = 0.0
    for _ in range(int(8.0 / env.step_dt)):
        x = obs["actor"].clone(); x[:, 48:55] = 0.0
        obs, *_ = env.step(pol(x)); t += env.step_dt
        z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        is_up = (-robot.data.projected_gravity_b[:, 2] > math.cos(math.radians(25))) & (z > up_z)
        first = torch.where(torch.isnan(first) & is_up, torch.full_like(first, t), first)
    ok = ~torch.isnan(first)
    lying = cos0 < math.cos(math.radians(40))
    q = torch.quantile(first[ok], torch.tensor([0.5, 0.9], device=DEV)) if ok.any() else [float("nan")] * 2
    print(f"stand teacher in {task}: spawned lying {lying.float().mean():.0%} (start z {float(z0.mean()):.3f}); up at the end "
          f"{is_up.float().mean():.1%}, ever up {ok.float().mean():.1%}; time to first up p50 {float(q[0]):.2f} s p90 {float(q[1]):.2f} s (up = tilt < 25° and z > {up_z:.3f})")
    env.close()


walk("Mjlab-VelStand-Flat-XgoDuck")
walk("Mjlab-Velocity-Flat-XgoDuck")
stand("Mjlab-VelStand-Flat-XgoDuck")
