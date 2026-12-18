"""Evaluate an XgoDuck VelStand checkpoint (.pt) the way velstand_teacher_rollout.py measured its teachers, so the
numbers compare directly (512 robots, Mjlab-VelStand-Flat-XgoDuck, pushes and topples off, no early terminations):
  get-up: every robot spawned lying (VelStand's lying spawns), 8 s: share up at the end, ever up, time to first up
          (up = tilt < 25 deg and trunk z > VelStand's recovered height). Teacher (StandUp 8000): 100%, p90 0.58 s.
  walk:   20 s of VelStand's twist commands, body commands at the walk's tiny ranges; head yaw within ±1.40 (the
          teachers' range) and ±2.96 (full): falls (tilt > 40 deg at any time), xy tracking error while up.
          Teacher (walk 5000) at ±1.40: 0.4% falls, 0.152 m/s.
  python docker/rocm/velstand_eval.py <model_N.pt> [robots]"""
import math
import sys

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

CKPT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 512
DEV = "cuda:0"


class Actor(torch.nn.Module):
    """rsl_rl actor from a checkpoint: empirical normalizer ((x - mean) / (std + 0.01)) + ELU MLP."""

    def __init__(self, path):
        super().__init__()
        sd = torch.load(path, map_location=DEV, weights_only=False)["actor_state_dict"]
        self.mean, self.std = sd["obs_normalizer._mean"].flatten(), sd["obs_normalizer._std"].flatten()
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        self.layers = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in idx]

    @torch.no_grad()
    def forward(self, x):
        x = (x - self.mean) / (self.std + 0.01)
        for j, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if j < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def make(prone, head_yaw, spawn=None):
    cfg = load_env_cfg("Mjlab-VelStand-Flat-XgoDuck")
    cfg.scene.num_envs = N
    cfg.episode_length_s = 60.0
    for k in [k for k in cfg.terminations if k != "time_out"]:
        cfg.terminations.pop(k)
    cfg.events.pop("topple_push", None)
    for k in [k for k in cfg.curriculum if k in ("prone_init_prob", "topple_push_range", "fell_over_disable", "head_pose_range", "body_pose_range")]:
        cfg.curriculum.pop(k)
    cfg.commands["head_pose"].ranges = ((-1.10, 1.10), (-1.10, 1.10), (-head_yaw, head_yaw), (-0.31, 0.31))
    cfg.commands["body_pose"].ranges = ((-0.002, 0.002),) * 3 + ((-0.02, 0.02),) * 3
    cfg.events["random_prone_init"].params["prone_prob"] = 1.0 if prone else 0.0
    cfg.events["random_prone_init"].params.update(spawn or {})
    return ManagerBasedRlEnv(cfg=cfg, device=DEV)


pol = Actor(CKPT)
for head_yaw in (1.40, 2.96):
    env = make(False, head_yaw)
    obs, _ = env.reset(); robot = env.scene["robot"]; tw = env.command_manager.get_term("twist")
    fell = torch.zeros(N, dtype=torch.bool, device=DEV); err = torch.zeros(N, device=DEV); n = 0
    for _ in range(int(20.0 / env.step_dt)):
        obs, *_ = env.step(pol(obs["actor"]))
        fell |= -robot.data.projected_gravity_b[:, 2] < math.cos(math.radians(40))
        e = (tw.command[:, :2] - robot.data.root_link_lin_vel_b[:, :2]).norm(dim=1)
        err += torch.where(fell, torch.zeros_like(e), e); n += 1
    print(f"walk, head yaw ±{head_yaw:.2f}: fell {fell.float().mean():.1%} of {N} in 20 s; xy tracking error while up "
          f"{float(err.sum() / (~fell).sum().clamp(min=1) / n):.3f} m/s")
    env.close()
# Lying spawns: VelStand's own (face-down / side) and face-up only (face_down_prob 0, side_prob 0).
for label, spawn in (("face-down/side", {}), ("face-up", {"face_down_prob": 0.0, "side_prob": 0.0})):
    env = make(True, 1.40, spawn)
    up_z = env.cfg.rewards["recovery_success"].params["up_z"]
    obs, _ = env.reset(); robot = env.scene["robot"]
    first = torch.full((N,), float("nan"), device=DEV); t = 0.0
    for _ in range(int(8.0 / env.step_dt)):
        obs, *_ = env.step(pol(obs["actor"])); t += env.step_dt
        z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        is_up = (-robot.data.projected_gravity_b[:, 2] > math.cos(math.radians(25))) & (z > up_z)
        first = torch.where(torch.isnan(first) & is_up, torch.full_like(first, t), first)
    ok = ~torch.isnan(first)
    q = torch.quantile(first[ok], torch.tensor([0.5, 0.9], device=DEV)).tolist() if ok.any() else [float("nan")] * 2
    print(f"get-up from lying {label}: up at the end {is_up.float().mean():.1%}, ever up {ok.float().mean():.1%}; "
          f"time to first up p50 {q[0]:.2f} s p90 {q[1]:.2f} s")
    env.close()
