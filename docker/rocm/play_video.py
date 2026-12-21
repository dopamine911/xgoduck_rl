"""Headless video of a trained policy (mjlab's `play` always opens a viewer, which fails without a display).

Same setup as mjlab 1.3.0's play script (play variant of the task, the task's runner, VideoRecorder), with the training
simulator settings of train.sh (dense Jacobian, njmax 512, sequential line search), then a plain policy loop.

  python docker/rocm/play_video.py <task> <checkpoint.pt> [steps=400] [num_envs=4]
Writes <checkpoint dir>/videos/play/*.mp4 (one video of all envs side by side, as mjlab records it).
"""

import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_microduck.tasks  # noqa: F401  registers the tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers import VideoRecorder

task, ckpt = sys.argv[1], Path(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
num_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 4

# PLAY_TRAIN_CFG=1: the training variant (keeps random pushes, e.g. with XGODUCK_PUSH_SCALE / XGODUCK_PUSH_INTERVAL).
env_cfg = load_env_cfg(task, play=not os.environ.get("PLAY_TRAIN_CFG"))
# PLAY_TWIST="vx,vy,wz": every robot gets this twist command (m/s, m/s, rad/s) for the whole video.
if os.environ.get("PLAY_TWIST") and "twist" in env_cfg.commands:
    _vx, _vy, _wz = (float(v) for v in os.environ["PLAY_TWIST"].split(","))
    _tw = env_cfg.commands["twist"]
    _tw.ranges.lin_vel_x, _tw.ranges.lin_vel_y, _tw.ranges.ang_vel_z = (_vx, _vx), (_vy, _vy), (_wz, _wz)
    for _attr in ("rel_standing_envs", "rel_forward_envs", "rel_turn_in_place_envs", "rel_backward_envs",
                  "rel_heading_envs", "rel_world_envs", "independent_command_fraction"):
        if hasattr(_tw, _attr):
            setattr(_tw, _attr, 0.0)
    if hasattr(_tw, "heading_command"):
        _tw.heading_command = False
        _tw.ranges.heading = None  # mjlab rejects a heading range without heading_command
    _tw.resampling_time_range = (1000.0, 1000.0)
    for _k in [k for k in env_cfg.curriculum if "standing" in k or "command" in k]:
        env_cfg.curriculum.pop(_k)
agent_cfg = load_rl_cfg(task)
env_cfg.scene.num_envs = num_envs
# PLAY_TERRAIN=pyramid_stairs: only that rough sub-terrain, at hard difficulty (0.7-1.0, as eval_rough's hard band).
if os.environ.get("PLAY_TERRAIN") and env_cfg.scene.terrain is not None and env_cfg.scene.terrain.terrain_generator:
    _g = env_cfg.scene.terrain.terrain_generator
    _name = os.environ["PLAY_TERRAIN"]
    _g.sub_terrains = {_name: _g.sub_terrains[_name]}
    _g.sub_terrains[_name].proportion = 1.0
    _g.curriculum, _g.num_rows, _g.num_cols, _g.difficulty_range = False, 3, 3, (0.7, 1.0)
# PLAY_PRONE=1.0: VelStand robots start lying (face-down / side / face-up), to show the get-up.
if os.environ.get("PLAY_PRONE") and "random_prone_init" in env_cfg.events:
    env_cfg.curriculum.pop("prone_init_prob", None)
    env_cfg.events["random_prone_init"].params.update(prone_prob=float(os.environ["PLAY_PRONE"]), face_down_prob=0.5)
env_cfg.sim.mujoco.jacobian = "dense"
env_cfg.sim.njmax = 512
env_cfg.sim.ls_parallel = False
# camera close on the robot (the task default is 5 m away at 320x240: the ~25 cm robot is a few pixels)
v = env_cfg.viewer
v.origin_type = type(v).OriginType.ASSET_BODY
v.entity_name, v.body_name = "robot", v.body_name or "trunk_base"
v.distance, v.elevation, v.azimuth = 0.8, -20.0, 135.0
v.width, v.height = 640, 480
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0", render_mode="rgb_array")
env = VideoRecorder(env, video_folder=ckpt.parent / "videos" / "play", step_trigger=lambda s: s == 0,
                    video_length=steps, disable_logger=True)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device="cuda:0")
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

obs = env.get_observations()
with torch.inference_mode():
    for _ in range(steps + 1):
        obs, _, _, _ = env.step(policy(obs))
env.close()
print("videos:", sorted(str(p) for p in (ckpt.parent / "videos" / "play").glob("*.mp4")))
