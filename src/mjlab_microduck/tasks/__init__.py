from mjlab_microduck.train_hook import maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()

# AMD GPUs: decide mjlab's GPU-graph check on ROCm (mjlab's own one crashes on AMD's Warp 1.16). No-op on CUDA and CPU.
from mjlab_microduck import amd_graphs

amd_graphs.apply()

# Upstream mjlab fixes for the pinned 1.3.0 (terrain debug sites off by default, mjlab #945). Any GPU.
from mjlab_microduck import mjlab_backports

mjlab_backports.apply()

import os

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}

    def load(self, path, load_cfg=None, *args, **kwargs):
        # XGODUCK_PAD_INPUTS=1: the checkpoint has fewer inputs than the models (observations were added at the end, e.g.
        # XGODUCK_ACTOR_SCAN): pad the first layer with zero weights (the resumed policy starts out unchanged) and the
        # input normalizer with mean 0.14 / std 0.1 (height-scan scale), and the optimizer's moments for those weights
        # with zeros, so training continues as before apart from the new inputs. (2026-12-20 test: a fresh optimizer and
        # std 0.03 broke the policy within 3 iterations: hard slopes 1% -> 59% falls.)
        if load_cfg is None and os.environ.get("XGODUCK_PAD_INPUTS", "") not in ("", "0"):
            import tempfile

            import torch
            sd = torch.load(path, map_location="cpu", weights_only=False)
            for part, model in (("actor_state_dict", self.alg.actor), ("critic_state_dict", self.alg.critic)):
                cur, old = model.state_dict(), sd[part]
                n_new, n_old = cur["mlp.0.weight"].shape[1], old["mlp.0.weight"].shape[1]
                if n_new == n_old:
                    continue
                assert n_new > n_old, f"{part}: model has {n_new} inputs, checkpoint {n_old}"
                k = n_new - n_old
                w = old["mlp.0.weight"]
                old["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], k, dtype=w.dtype)], dim=1)
                # XGODUCK_PAD_MEAN / XGODUCK_PAD_STD: normaliser start for the new columns (default height-scan scale;
                # ToF inputs are distance / clip, mostly near 1).
                _pm = float(os.environ.get("XGODUCK_PAD_MEAN") or 0.14)
                _ps = float(os.environ.get("XGODUCK_PAD_STD") or 0.1)
                for key, fill in (("obs_normalizer._mean", _pm), ("obs_normalizer._var", _ps ** 2), ("obs_normalizer._std", _ps)):
                    v = old[key]
                    old[key] = torch.cat([v, torch.full((*v.shape[:-1], k), fill, dtype=v.dtype)], dim=-1)
                for st in sd["optimizer_state_dict"]["state"].values():
                    if "exp_avg" in st and tuple(st["exp_avg"].shape) == tuple(w.shape):
                        m, v = st["exp_avg"], st["exp_avg_sq"]
                        st["exp_avg"] = torch.cat([m, torch.zeros(m.shape[0], k, dtype=m.dtype)], dim=1)
                        # second moment: the row's mean (zero would make Adam's first steps ~3x lr per new weight)
                        st["exp_avg_sq"] = torch.cat([v, v.mean(dim=1, keepdim=True).expand(-1, k)], dim=1)
                print(f"[runner] XGODUCK_PAD_INPUTS: {part} {n_old} -> {n_new} inputs (new columns: zero weights; Adam moments zero / row-mean)")
            tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
            torch.save(sd, tmp.name)
            path, load_cfg = tmp.name, {"actor": True, "critic": True, "optimizer": True, "iteration": True}
        # XGODUCK_LOAD_ACTOR_ONLY=1: resume the actor (and the iteration, so curricula continue) but start a fresh critic
        # and optimizer, e.g. when the critic's observations changed (XGODUCK_CRITIC_SCAN).
        if load_cfg is None and os.environ.get("XGODUCK_LOAD_ACTOR_ONLY", "") not in ("", "0"):
            load_cfg = {"actor": True, "iteration": True}
            print(f"[runner] XGODUCK_LOAD_ACTOR_ONLY: loading actor + iteration from {path}; critic and optimizer fresh")
        return super().load(path, load_cfg, *args, **kwargs)


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    DESCENT_END as _GP_DESCENT_END,
    HOLD_END as _GP_HOLD_END,
    RISE_END as _GP_RISE_END,
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
    MicroduckBallKickLeftRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Same with the LEFT foot (separate run / experiment ball_kick_left). The right task
# follows the module-level KICK_FOOT flag (default "right").
register_mjlab_task(
    task_id="Mjlab-BallKickLeft-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(kick_foot="left"),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True, kick_foot="left"),
    rl_cfg=MicroduckBallKickLeftRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand/StandUp → robot_allcollisions_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# allcollisions backlash robot — same model as their base task in each case.
_BL_ALLCOL = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg,
     MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG),  # VelStand runs on the full-collision model (microduck_rl c4cf4dad)
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg,
     MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG),  # VelStand runs on the full-collision model (microduck_rl c4cf4dad)
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_ALLCOL),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# XgoDuck velocity: walk recipe with the XgoDuck XML and spawn height.
from copy import deepcopy
from dataclasses import replace

import math

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_SIT_Z,
    XGODUCK_STAND_Z,
    XGODUCK_STANDUP_ROBOT_CFG,
    XGODUCK_SITSTAND_ROBOT_CFG,
    XGODUCK_WALK_ROBOT_CFG,
    XGODUCK_WALK_STAND_Z,
)
from . import mdp as microduck_mdp
from .microduck_standup_env_cfg import STAND_Z as _MICRODUCK_STANDUP_STAND_Z

# Drop-from-air standup: 10 cm above measured stand height, 2 s frozen, then rise.
_XGODUCK_STANDUP_DROP_DZ = 0.10
_XGODUCK_STANDUP_FREEZE_S = 2.0
# 2 s freeze + MicroDuck's 6 s rise window.
_XGODUCK_STANDUP_EPISODE_S = 8.0

# view.py pick_conf (deg): legs + neck/head so the mouth can reach the floor.
_XGODUCK_PICK_POSE = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": math.radians(-5),
    "left_hip_pitch": math.radians(-80),
    "left_knee": 0.0,
    "left_ankle": math.radians(50),
    "neck_pitch": math.radians(-120),
    "head_pitch": math.radians(-90),
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": math.radians(5),
    "right_hip_pitch": math.radians(80),
    "right_knee": 0.0,
    "right_ankle": math.radians(-50),
}

# TensorBoard logs under logs/rsl_rl/xgoduck_velocity/.
XgoduckRlCfg = replace(
    MicroduckRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_velocity",
    run_name="xgoduck",
    upload_model=False,
)


from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .xgoduck_physics import configure_xgoduck_physics


def _xgoduck_velocity_cfg(**kwargs):
    return _apply_xgoduck_walk(make_microduck_velocity_env_cfg(**kwargs), **kwargs)


def _apply_xgoduck_walk(cfg, robot_cfg=None, command_mix=True, **kwargs):
    """XgoDuck's walking setup on a config built by MicroDuck's walking factory (Velocity, VelStand): robot, rough
    terrain options, pushes, observation noise, walking rewards, command mix (command_mix=False keeps the caller's),
    physics and command latency. robot_cfg: default the walk model."""
    # MicroDuck's legacy head list includes bearing_roll, a right hip on XgoDuck.
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = (
            "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft",
        )
    cfg.scene.entities = {"robot": deepcopy(robot_cfg if robot_cfg is not None else XGODUCK_WALK_ROBOT_CFG)}
    # reset_root_state_uniform ADDS these offsets to InitialStateCfg.pos.
    # HOME already leaves 1 mm below the soles; do not add the height again
    # or sample negative offsets that push the feet into the floor.
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    if kwargs.get("rough", False):
        # Random terrain (the generator default, as upstream MicroDuck): every tile gets a random difficulty, so the
        # robots train on all of it from the start. Ordered rows (curriculum=True) were tried here and failed for this
        # robot: mjlab's terrain_levels_vel promotes only at > size/2 = 4 m from the spawn in one 20 s episode, out of
        # reach at <= 0.4 m/s with turning commands, so every robot sank to the easiest row and stayed there
        # (2026-12-15/16, 6,915 iterations, terrain level 0.00). The terrain_levels term stays, as upstream; with random
        # rows it only moves robots between equally mixed rows.
        cfg.scene.terrain.terrain_generator.curriculum = False
        # Random mode builds rows x num_cols tiles (ordered mode one column per terrain type). At 10 x 20 that is
        # 21,372 geoms (ordered: 3,224), and every world keeps every geom's pose: at 4,096 envs it filled a 32 GB
        # Radeon AI PRO R9700 (crash at iteration ~62, 2026-12-16). 10 x 4 = 40 random tiles, the ordered run's size,
        # about 100 robots per tile. The play variant sets its own 5 x 5.
        if not kwargs.get("play", False):
            cfg.scene.terrain.terrain_generator.num_cols = 4
        # XGODUCK_ROUGH_TERRAIN=curriculum: ordered rows (easy -> hard, one column per terrain type) with a per-robot
        # rule this robot can meet (terrain_curriculum.py: up after a full episode with low tracking error, down after
        # a fall). Default "random" keeps the setting above.
        # XGODUCK_ROUGH_TERRAIN=curriculum-mixed: the same, and each reset robot gets a random terrain type (its level
        # stays), so every robot keeps practising every type.
        _rough_mode = os.environ.get("XGODUCK_ROUGH_TERRAIN", "random")
        if _rough_mode in ("curriculum", "curriculum-mixed") and not kwargs.get("play", False):
            from mjlab.managers.curriculum_manager import CurriculumTermCfg as _CurriculumTermCfg

            from .terrain_curriculum import terrain_levels_robot

            cfg.scene.terrain.terrain_generator.curriculum = True
            cfg.curriculum["terrain_levels"] = _CurriculumTermCfg(
                func=terrain_levels_robot,
                # XGODUCK_PROMOTE_ERROR: tracking-error bar for moving up a level (default 0.15)
                params={"command_name": "twist", "promote_error": float(os.environ.get("XGODUCK_PROMOTE_ERROR", "0.15")),
                        "shuffle_types": _rough_mode == "curriculum-mixed"},
            )
        # XGODUCK_ROUGH_TERRAIN=random-hard: random terrain as the default, with tile difficulty drawn from 0.4-1.0
        # instead of 0-1 (more hard tiles; the flat tiles stay as easy ground). A comparison for the curricula.
        if _rough_mode == "random-hard" and not kwargs.get("play", False):
            cfg.scene.terrain.terrain_generator.difficulty_range = (0.4, 1.0)
        # XGODUCK_DIFFICULTY_RANGE="0.4,1.0": the terrain difficulty spanned by the rows (any mode). In curriculum modes
        # robots settle around level 6 of 9; a range starting at 0.4 puts that level at difficulty ~0.76 instead of ~0.6.
        if os.environ.get("XGODUCK_DIFFICULTY_RANGE") and not kwargs.get("play", False):
            _lo, _hi = (float(v) for v in os.environ["XGODUCK_DIFFICULTY_RANGE"].split(","))
            cfg.scene.terrain.terrain_generator.difficulty_range = (_lo, _hi)
        # XGODUCK_ROUGH_PROPORTIONS="flat=0.1,pyramid_stairs=0.25,random_grid=0.3,pyramid_slope=0.35": sub-terrain shares
        # (tiles in random mode, robots per column in ordered mode, type draws in curriculum-mixed). Unset: as above.
        # XGODUCK_SLOPE_TERRAIN=box: pyramid slopes from solid convex blocks instead of a heightfield (heightfield
        # contacts trip walking feet even on flat ground: box_slope_terrain.py). Same slope_range and platform.
        if os.environ.get("XGODUCK_SLOPE_TERRAIN", "hfield") == "box":
            from .box_slope_terrain import BoxPyramidSlopedTerrainCfg

            _subs = cfg.scene.terrain.terrain_generator.sub_terrains
            _hf = _subs["pyramid_slope"]
            _subs["pyramid_slope"] = BoxPyramidSlopedTerrainCfg(
                proportion=_hf.proportion, size=_hf.size, slope_range=_hf.slope_range,
                platform_width=_hf.platform_width)
        _props = os.environ.get("XGODUCK_ROUGH_PROPORTIONS", "")
        if _props and not kwargs.get("play", False):
            _subs = cfg.scene.terrain.terrain_generator.sub_terrains
            for _item in _props.split(","):
                _name, _value = _item.split("=")
                _subs[_name.strip()].proportion = float(_value)
    if "push_robot" in cfg.events:
        # XGODUCK_PUSH_SCALE=1.5: stronger random pushes (velocity range x 1.5; default 1 = ±0.3 m/s).
        _push = 0.3 * float(os.environ.get("XGODUCK_PUSH_SCALE", "1"))
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-_push, _push),
            "y": (-_push, _push),
        }
        # XGODUCK_PUSH_INTERVAL="1,3": seconds between random pushes (default 2-5 s).
        cfg.events["push_robot"].interval_range_s = tuple(
            float(v) for v in os.environ.get("XGODUCK_PUSH_INTERVAL", "2,5").split(","))
        # Robustness switches (sim2sim physics stress 2026-12-31: a 30% softer servo gain gave 8.3 falls against 3.3,
        # walking 42% against 68%; armature x1.5 7.4 falls; trunk mass +20% no effect).
        # XGODUCK_KP_RANGE="0.7,1.3": servo firmware gain x U(range) per episode (mdp.randomize_delayed_actuator_gains;
        # training otherwise uses kp_fw 5 exactly).
        if os.environ.get("XGODUCK_KP_RANGE"):
            _lo, _hi = (float(v) for v in os.environ["XGODUCK_KP_RANGE"].split(","))
            cfg.events["randomize_motor_gains"] = EventTermCfg(
                func=microduck_mdp.randomize_delayed_actuator_gains, mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot"), "operation": "scale",
                        "kp_range": (_lo, _hi), "kd_range": (1.0, 1.0), "per_env": True})
        # XGODUCK_COM_RANGE=0.025: final trunk centre-of-mass range (m) of the com_range curriculum, reached after
        # 500 iterations (default stages 3 / 5 / 10 / 15 mm at 0 / 500 / 1,000 / 1,500 iterations). The startup
        # base_com (+-2.5 cm) selects no body, so this curriculum is what moves the centre of mass.
        if os.environ.get("XGODUCK_COM_RANGE") and "com_range" in cfg.curriculum:
            _r = float(os.environ["XGODUCK_COM_RANGE"])
            cfg.curriculum["com_range"].params["range_stages"] = [{"step": 0, "range": min(0.003, _r)},
                                                                  {"step": 12000, "range": _r}]
        # XGODUCK_ARMATURE_RANGE="0.8,1.4": servo armature scale range (default 0.9-1.1).
        if os.environ.get("XGODUCK_ARMATURE_RANGE") and "randomize_armature" in cfg.events:
            cfg.events["randomize_armature"].params["ranges"] = tuple(
                float(v) for v in os.environ["XGODUCK_ARMATURE_RANGE"].split(","))
        # XGODUCK_PUSH_STILL_SCALE=0.4: pushes x 0.4 for robots told to stand or turn on the spot (walking command
        # below 0.05 m/s), so 2.5x pushes become normal-strength there (mdp.push_by_setting_velocity_still_scaled).
        if os.environ.get("XGODUCK_PUSH_STILL_SCALE"):
            cfg.events["push_robot"].func = microduck_mdp.push_by_setting_velocity_still_scaled
            cfg.events["push_robot"].params["still_scale"] = float(os.environ["XGODUCK_PUSH_STILL_SCALE"])
            cfg.events["push_robot"].params["still_threshold"] = 0.05
    actor = cfg.observations["actor"].terms
    actor["base_ang_vel"].noise.n_min = -0.06
    actor["base_ang_vel"].noise.n_max = 0.06
    actor["projected_gravity"].noise.n_min = -0.03
    actor["projected_gravity"].noise.n_max = 0.03
    actor["joint_pos"].noise.n_min = -0.01
    actor["joint_pos"].noise.n_max = 0.01
    cfg.rewards["pose"].weight = 1.3 * 0.75
    # XGODUCK_LIN_WEIGHT: weight of the speed tracking reward (default 3.0).
    cfg.rewards["track_linear_velocity"].weight = float(os.environ.get("XGODUCK_LIN_WEIGHT", "3.0"))
    # XGODUCK_TURN_WEIGHT: weight of the turn-rate tracking reward (default 3.0). Strong training pushes (x3) cost turn
    # tracking (yaw-rate error 0.52 -> ~0.8 rad/s, 2026-12-21).
    cfg.rewards["track_angular_velocity"].weight = float(os.environ.get("XGODUCK_TURN_WEIGHT", "3.0"))
    # Tighten yaw independently; keep roll/pitch angular-rate tolerance unchanged.
    cfg.rewards["track_angular_velocity"].func = microduck_mdp.track_angular_velocity_split_std
    cfg.rewards["track_angular_velocity"].params.update(std=0.48, xy_std=math.sqrt(0.5))
    # XGODUCK_YAW_ONLY=1: the turn reward counts yaw only (roll/pitch factor off; xy_std huge). The factor
    # exp(-|w_xy|^2 / 0.5) averages ~0.5 for a walking policy and ~0.9 for one that barely walks (eval_rough
    # EVAL_REWARDS, 2026-12-22), so walking halves the turn reward: an incentive to stop walking. Roll/pitch
    # rate stays penalised by body_ang_vel.
    if os.environ.get("XGODUCK_YAW_ONLY") == "1":
        cfg.rewards["track_angular_velocity"].params["xy_std"] = 1.0e6
    # XGODUCK_BODY_ANGVEL_WEIGHT: weight of the roll/pitch-rate penalty body_ang_vel (default -0.05, ~-0.03/step). With
    # YAW_ONLY the factor no longer steadies the body: E74 rocked more (factor 0.40 vs 0.50) and fell more without any
    # turn commands (12.9 vs 10.5). A stronger separate penalty steadies the body without cutting the turn reward.
    if os.environ.get("XGODUCK_BODY_ANGVEL_WEIGHT"):
        cfg.rewards["body_ang_vel"].weight = float(os.environ["XGODUCK_BODY_ANGVEL_WEIGHT"])
    # XGODUCK_LIN_STD: tolerance of the speed tracking kernel exp(-err^2 / std^2) (default 0.22). At 0.22 a robot
    # standing still still earns 81% of the reward at a 0.1 m/s command and 44% at 0.2: slow walking costs little.
    # At 0.15: 64% and 17%. E76 (YAW_ONLY + body_ang_vel -0.5) walked only 70% of the commanded speed.
    cfg.rewards["track_linear_velocity"].params["std"] = float(os.environ.get("XGODUCK_LIN_STD") or "0.22")
    cfg.rewards["foot_swing_height"].weight = -0.25
    # XGODUCK_CRITIC_SCAN=1: the critic also gets a terrain height scan around the robot (0.6 x 0.4 m grid at 5 cm,
    # yaw-aligned, from the trunk). The actor stays blind (deployable without a sensor); a better-informed critic may
    # teach stepping down stairs. Changes the critic's input size: resume with XGODUCK_LOAD_ACTOR_ONLY=1.
    # XGODUCK_ACTOR_SCAN=1: the same scan for the actor too (not deployable without a sensor: an upper bound for what
    # seeing the ground is worth). Implies the critic scan. Resume with XGODUCK_PAD_INPUTS=1.
    if os.environ.get("XGODUCK_ACTOR_SCAN", "") not in ("", "0"):
        os.environ["XGODUCK_CRITIC_SCAN"] = "1"
    if os.environ.get("XGODUCK_CRITIC_SCAN", "") not in ("", "0"):
        from mjlab.envs.mdp.observations import height_scan as _height_scan
        from mjlab.managers import ObservationTermCfg as _ObsTermCfg
        from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg

        cfg.scene.sensors = (*cfg.scene.sensors, RayCastSensorCfg(
            name="base_height_scan",
            frame=ObjRef(type="body", name="trunk_base", entity="robot"),
            pattern=GridPatternCfg(size=(0.6, 0.4), resolution=0.05),
            ray_alignment="yaw", max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,),
        ))
        cfg.observations["critic"].terms["height_scan"] = _ObsTermCfg(
            func=_height_scan, params={"sensor_name": "base_height_scan"})
        if os.environ.get("XGODUCK_ACTOR_SCAN", "") not in ("", "0"):
            cfg.observations["actor"].terms["height_scan"] = _ObsTermCfg(
                func=_height_scan, params={"sensor_name": "base_height_scan"})
    # XGODUCK_TOF=1: the head's VL53L5CX (8 x 8 zones, 45 deg, 5 frames/s) as 64 more actor and critic inputs,
    # appended after the existing ones (tasks/tof.py: geometry, zone order, noise). The critic gets a clean copy (no
    # noise or dropouts). XGODUCK_TOF_PITCH (deg, default 0 = level at HOME) tilts the sensor down,
    # XGODUCK_TOF_CLIP (m, default 1.5) caps the reading. Resume a blind checkpoint with XGODUCK_PAD_INPUTS=1.
    # Not deployable as is: runtime 0.3.10 feeds exactly 61 inputs and does not pass the ToF to the policy.
    if os.environ.get("XGODUCK_TOF", "") not in ("", "0"):
        from mjlab.managers import ObservationTermCfg as _ObsTermCfg
        from mjlab.sensor import ObjRef, RayCastSensorCfg
        from mjlab_microduck.tasks.tof import ZONE_FOVY_DEG, ToFPatternCfg, tof_zones

        _clip = float(os.environ.get("XGODUCK_TOF_CLIP") or 1.5)
        cfg.scene.sensors = (*cfg.scene.sensors, RayCastSensorCfg(
            name="head_tof",
            frame=ObjRef(type="site", name="tof", entity="robot"),
            pattern=ToFPatternCfg(width=8, height=8, fovy=ZONE_FOVY_DEG,
                                  pitch_deg=float(os.environ.get("XGODUCK_TOF_PITCH") or 0.0)),
            ray_alignment="base", max_distance=3.5, exclude_parent_body=True,
            include_geom_groups=tuple(int(g) for g in (os.environ.get("XGODUCK_TOF_GROUPS") or "0").split(",")),
        ))
        _p = {"sensor_name": "head_tof", "clip": _clip, "period_steps": 10}
        cfg.observations["actor"].terms["tof"] = _ObsTermCfg(func=tof_zones, params=dict(_p))
        cfg.observations["critic"].terms["tof"] = _ObsTermCfg(
            func=tof_zones, params={**_p, "noise_frac": 0.0, "noise_abs": 0.0, "dropout": 0.0})
    # XGODUCK_FOOT_TARGET=0.03: foot lift target (m) of foot_clearance and foot_swing_height (default 0.02). Hard
    # stairs are up to 1.5 cm per step and bumps up to 1 cm (Velocity-Rough), so 2 cm leaves 5 mm over a stair edge.
    if os.environ.get("XGODUCK_FOOT_TARGET"):
        for _name in ("foot_clearance", "foot_swing_height"):
            cfg.rewards[_name].params["target_height"] = float(os.environ["XGODUCK_FOOT_TARGET"])
    from .xgoduck_walk_rewards import feet_air_time_centered, joint_pos_soft_limit_count
    cfg.rewards["air_time"].func = feet_air_time_centered
    cfg.rewards["air_time"].params.update(
        threshold_min=0.125, threshold_max=0.30, center_bonus=0.5,
    )
    cfg.rewards["air_time"].weight = 2.5
    cfg.rewards["foot_clearance"].weight = -10.0
    cfg.commands["twist"].ranges.ang_vel_z = (-1.5, 1.5)
    # One fixed point per violating servo joint, irrespective of excess distance.
    cfg.rewards["dof_pos_limits"].func = joint_pos_soft_limit_count
    cfg.rewards["dof_pos_limits"].weight = -1.0
    # Keep the hips near HOME at low commanded speed, while allowing turns.
    cfg.rewards["hip_yaw_home"] = RewardTermCfg(
        func=microduck_mdp.joint_pos_l1_when_standing,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=("left_hip_yaw", "right_hip_yaw"),
            ),
            "command_name": "twist",
            "linear_threshold": 0.03,
            "angular_threshold": 1e-6,
        },
    )
    # Mutually exclusive sampling: seven independent commands at 10% each,
    # with the remaining 30% uniformly mixing body-frame vx, vy and yaw rate.
    if command_mix and not kwargs.get("play", False):
        command = cfg.commands["twist"]
        command.independent_command_fraction = 0.10
        # XGODUCK_INDEP_MIN_FRAC: lowest command of the single-axis practice sets, as a share of the axis maximum
        # (default 0.4; mdp.VelocityCommandCommandOnly).
        if os.environ.get("XGODUCK_INDEP_MIN_FRAC"):
            command.independent_min_frac = float(os.environ["XGODUCK_INDEP_MIN_FRAC"])
        command.rel_standing_envs = 0.10
        command.rel_forward_envs = 0.0
        command.rel_turn_in_place_envs = 0.0
        command.rel_backward_envs = 0.0
        command.rel_heading_envs = 0.0
        command.heading_command = False
        # XGODUCK_TURN_ONLY="0.6": turn-on-the-spot practice only: no walking command, yaw rate uniform in +-value,
        # no single-axis buckets, no standing robots (a short focused stage before mixed training again).
        # XGODUCK_FOCUS="vx,vy,wz": the same for any mix of axes, each command uniform in +-max (0 switches an axis off),
        # e.g. "0,0.3,0" for sidestep practice. XGODUCK_TURN_ONLY=w equals XGODUCK_FOCUS="0,0,w".
        _focus = os.environ.get("XGODUCK_FOCUS") or (f"0,0,{os.environ['XGODUCK_TURN_ONLY']}"
                                                     if os.environ.get("XGODUCK_TURN_ONLY") else "")
        if _focus:
            _fx, _fy, _fw = (float(v) for v in _focus.split(","))
            command.ranges.lin_vel_x, command.ranges.lin_vel_y, command.ranges.ang_vel_z = (-_fx, _fx), (-_fy, _fy), (-_fw, _fw)
            command.independent_command_fraction = 0.0
            command.rel_standing_envs = 0.0
        command.ranges.heading = None
        command.rel_world_envs = 0.0
        cfg.curriculum.pop("standing_envs", None)
    # Hip yaw inward stop is 0.22 rad.
    _std_s = dict(cfg.rewards["pose"].params["std_standing"])
    _std_w = dict(cfg.rewards["pose"].params["std_walking"])
    _std_r = dict(cfg.rewards["pose"].params["std_running"])
    _std_s[r".*hip_yaw.*"] = 0.05
    _std_w[r".*hip_yaw.*"] = 0.15
    _std_r[r".*hip_yaw.*"] = 0.25
    _std_w[r".*hip_roll.*"] = math.radians(5.0)
    _std_r[r".*hip_roll.*"] = math.radians(8.0)
    cfg.rewards["pose"].params["std_standing"] = _std_s
    cfg.rewards["pose"].params["std_walking"] = _std_w
    cfg.rewards["pose"].params["std_running"] = _std_r
    if kwargs.get("play", False):
        # Playback should show the policy without random velocity kicks.
        cfg.events.pop("push_robot", None)
        # Match the requested Walk playback posture; the training curriculum
        # must not re-enable random head commands after entering play.
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        cfg.commands["head_pose"].zero_command_prob = 1.0
        cfg.curriculum.pop("head_pose_range", None)
    cfg = configure_xgoduck_physics(cfg)
    # Walk command latency: 1-6 physics steps at 5 ms = 5-30 ms.
    # configure_xgoduck_physics returns a deep copy; other tasks keep their delay.
    # XGODUCK_DELAY_MIN / XGODUCK_DELAY_MAX override the range (physics steps of 5 ms). Sim-to-sim delay curve
    # (2026-12-24): with a fixed total command delay the Rough policy is fine to 15 ms on hard ground and 30 ms on
    # flat ground, failing from 40 ms (the shipped walk policy fails at the same point on flat ground).
    for servo in cfg.scene.entities["robot"].articulation.actuators:
        servo.delay_min_lag = int(os.environ.get("XGODUCK_DELAY_MIN") or 1)
        servo.delay_max_lag = int(os.environ.get("XGODUCK_DELAY_MAX") or 6)
    return cfg


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-XgoDuck",
    env_cfg=_xgoduck_velocity_cfg(),
    play_env_cfg=_xgoduck_velocity_cfg(play=True),
    rl_cfg=XgoduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-XgoDuck",
    env_cfg=_xgoduck_velocity_cfg(rough=True),
    play_env_cfg=_xgoduck_velocity_cfg(play=True, rough=True),
    rl_cfg=XgoduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# XgoDuck StandUp / GroundPick / SitStand use the full-contact model.
# Heights measured on the upstream trunk are shifted to XGODUCK_STAND_Z.
XgoduckStandUpRlCfg = replace(
    MicroduckStandUpRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_standup",
    run_name="xgoduck",
    upload_model=False,
)
XgoduckGroundPickRlCfg = replace(
    MicroduckGroundPickRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_ground_pick",
    run_name="xgoduck",
    upload_model=False,
)
XgoduckSitStandRlCfg = replace(
    MicroduckSitStandRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_sitstand",
    run_name="xgoduck",
    upload_model=False,
)


def _retarget_xgoduck_standup(cfg):
    """Retarget standup heights, drop+freeze reset, and HOME head commands."""
    stand = XGODUCK_STAND_Z
    sit = XGODUCK_SIT_Z
    dz = stand - _MICRODUCK_STANDUP_STAND_Z
    r = cfg.rewards
    for name in (
        "height_stand",
        "height_stand_sharp",
        "height_stand_l1",
        "standing_composite",
    ):
        r[name].params["target_height"] = stand
    r["com_upward_velocity"].params["max_height"] = stand + 0.010
    r["upright_sharp"].params["height_low"] = sit
    r["upright_sharp"].params["height_high"] = stand
    r["arrival_damping"].params["height_low"] += dz
    r["arrival_damping"].params["height_high"] += dz
    if "head_pose_bias" in r:
        r["head_pose_bias"].params["gate_height_low"] += dz
        r["head_pose_bias"].params["gate_height_high"] += dz
    if "body_pose_tracking" in r:
        r["body_pose_tracking"].params["nominal_height"] = stand

    drop_z = stand + _XGODUCK_STANDUP_DROP_DZ
    cfg.events["set_ground_state"].func = microduck_mdp.set_random_drop_state
    cfg.events["set_ground_state"].params = {
        "drop_z_min": drop_z - 0.005,
        "drop_z_max": drop_z + 0.005,
        "euler_abs_max": math.pi,
    }
    cfg.curriculum.pop("ground_state_mix", None)
    # StandUp holds the head at HOME instead of sampling head commands.
    cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    cfg.commands["head_pose"].zero_command_prob = 1.0
    cfg.curriculum.pop("head_pose_range", None)
    cfg.episode_length_s = _XGODUCK_STANDUP_EPISODE_S

    joint = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = microduck_mdp.FreezeThenJointPositionActionCfg(
        entity_name=joint.entity_name,
        actuator_names=joint.actuator_names,
        scale=joint.scale,
        offset=joint.offset,
        preserve_order=joint.preserve_order,
        use_default_offset=joint.use_default_offset,
        clip=joint.clip,
        freeze_s=_XGODUCK_STANDUP_FREEZE_S,
    )
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].func = (
            microduck_mdp.push_by_setting_velocity_after_delay
        )
        cfg.events["push_robot"].params["delay_s"] = _XGODUCK_STANDUP_FREEZE_S

    cfg.sim.nconmax = 200
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50
    return configure_xgoduck_physics(cfg)


def _xgoduck_standup_cfg(**kwargs):
    from mjlab.managers import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from .standup_hip_home import standup_joint_home_l1

    cfg = make_microduck_standup_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_STANDUP_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg = _retarget_xgoduck_standup(cfg)
    arrival = cfg.rewards["arrival_damping"].params
    for axis in ("yaw", "roll"):
        cfg.rewards[f"hip_{axis}_home_l1"] = RewardTermCfg(
            func=standup_joint_home_l1, weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(f"left_hip_{axis}", f"right_hip_{axis}"),
                ),
                "height_low": arrival["height_low"],
                "height_high": arrival["height_high"],
                "tilt_full_deg": arrival["tilt_full_deg"],
                "tilt_zero_deg": arrival["tilt_zero_deg"],
                "freeze_s": cfg.actions["joint_pos"].freeze_s,
            },
        )
    from .standup_training_rewards import configure_pose_tilt_gate, configure_standup_penalty_course
    cfg = configure_pose_tilt_gate(cfg, minimum_gate=.5)
    return configure_standup_penalty_course(cfg)


def _xgoduck_ground_pick_cfg(**kwargs):
    from mjlab.managers import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    cfg = make_microduck_ground_pick_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_STANDUP_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        XGODUCK_STAND_Z - 0.005,
        XGODUCK_STAND_Z + 0.005,
    )
    # Hip yaw/roll stay at the default pose during the crouch.
    cfg.rewards["hip_yaw_roll_hold"] = RewardTermCfg(
        func=microduck_mdp.joint_deviation_l1,
        weight=-7.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=(r".*hip_yaw.*", r".*hip_roll.*")
            ),
        },
    )
    # Measured send_conf crouch balances at gx≈0.54 (~33° forward), gy≈0.
    cfg.rewards["descent_gravity_x"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_gravity_x_phased,
        weight=1.0,
        params={
            "command_name": "twist",
            "max_forward": 0.65,
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    cfg.rewards["descent_gravity_y_abs"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_gravity_y_abs_phased,
        weight=-1.0,
        params={
            "command_name": "twist",
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    cfg.rewards["mouth_ground_proximity"].params["std"] = 0.04
    cfg.rewards["neck_vel_descent"].weight = -0.01
    # Light STAND↔pick interpolation (view.py pick_conf). Down-gate via blend.
    cfg.rewards["descent_pick_pose"] = RewardTermCfg(
        func=microduck_mdp.phase_pose_track,
        weight=1.0,
        params={
            "command_name": "twist",
            "std": 0.4,
            "target_pose": _XGODUCK_PICK_POSE,
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    return configure_xgoduck_physics(cfg)


def _retarget_xgoduck_sitstand(cfg):
    """Shift MicroDuck sit/stand heights onto XGODUCK kinematic trunk z."""
    stand = XGODUCK_STAND_Z
    sit = XGODUCK_SIT_Z
    r = cfg.rewards
    for name in (
        "posture_height",
        "posture_height_sharp",
        "posture_height_l1",
        "posture_stillness",
        "posture_composite",
    ):
        r[name].params["sit_z"] = sit
        r[name].params["stand_z"] = stand
    r["rise_bootstrap"].params["max_height"] = stand + 0.010
    # MicroDuck: SIT_UPRIGHT_Z = SIT_Z + 0.015, STAND_UPRIGHT_Z = STAND_Z - 0.015
    r["upright_while_tall"].params["height_low"] = sit + 0.015
    r["upright_while_tall"].params["height_high"] = stand - 0.015
    cfg.commands["twist"].sit_z = sit
    cfg.commands["twist"].stand_z = stand
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        stand - 0.005,
        stand + 0.005,
    )
    gs = cfg.events["set_ground_state"].params
    gs["sitting_z_min"] = sit
    gs["sitting_z_max"] = sit + 0.015
    gs["standing_z_min"] = stand - 0.005
    gs["standing_z_max"] = stand + 0.005
    return configure_xgoduck_physics(cfg)


def _xgoduck_sitstand_cfg(**kwargs):
    cfg = make_microduck_sitstand_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_SITSTAND_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg = _retarget_xgoduck_sitstand(cfg)
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = (
            "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft",
        )
    # Preserve servo reset noise, but always reset tiny passive hinges to zero.
    reset = cfg.events["reset_robot_joints"]
    passive_reset = deepcopy(reset)
    reset.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_).*",),
    )
    passive_reset.params.update(
        asset_cfg=SceneEntityCfg("robot", joint_names=(r"^passive_.*_backlash$",)),
        position_range=(0.0, 0.0), velocity_range=(0.0, 0.0),
    )
    cfg.events["reset_backlash_joints"] = passive_reset
    # XgoDuck neck pitch HOME is +20°, upper stop +60°: cap positive
    # commands at +36° (90% of the remaining travel), rather than +63°.
    for stage in cfg.curriculum["head_pose_range"].params["range_stages"]:
        ranges = list(stage["ranges"])
        lo, hi = ranges[0]
        ranges[0] = (lo, min(hi, math.radians(36)))
        stage["ranges"] = tuple(ranges)
    if kwargs.get("play", False):
        cfg.events.pop("push_robot", None)
        cfg.curriculum.pop("push_magnitude", None)
    return configure_xgoduck_physics(cfg)


register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-XgoDuck",
    env_cfg=_xgoduck_standup_cfg(),
    play_env_cfg=_xgoduck_standup_cfg(play=True),
    rl_cfg=XgoduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-XgoDuck",
    env_cfg=_xgoduck_standup_cfg(rough=True),
    play_env_cfg=_xgoduck_standup_cfg(play=True, rough=True),
    rl_cfg=XgoduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-XgoDuck",
    env_cfg=_xgoduck_ground_pick_cfg(),
    play_env_cfg=_xgoduck_ground_pick_cfg(play=True),
    rl_cfg=XgoduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-XgoDuck",
    env_cfg=_xgoduck_ground_pick_cfg(rough=True),
    play_env_cfg=_xgoduck_ground_pick_cfg(play=True, rough=True),
    rl_cfg=XgoduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-XgoDuck",
    env_cfg=_xgoduck_sitstand_cfg(),
    play_env_cfg=_xgoduck_sitstand_cfg(play=True),
    rl_cfg=XgoduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-XgoDuck",
    env_cfg=_xgoduck_sitstand_cfg(rough=True),
    play_env_cfg=_xgoduck_sitstand_cfg(play=True, rough=True),
    rl_cfg=XgoduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# XgoDuck dynamic tricks (flat terrain); default BallKick is right-footed.
from .xgoduck_tricks_env_cfg import (
    make_xgoduck_ball_kick_env_cfg, make_xgoduck_roulade_env_cfg,
    XgoduckBallKickRlCfg, XgoduckBallKickLeftRlCfg, XgoduckRouladeRlCfg,
)

for _task_id, _factory, _kwargs, _runner_cfg in (
    ("Mjlab-BallKick-Flat-XgoDuck", make_xgoduck_ball_kick_env_cfg,
     {"kick_foot": "right"}, XgoduckBallKickRlCfg),
    ("Mjlab-BallKick-Left-Flat-XgoDuck", make_xgoduck_ball_kick_env_cfg,
     {"kick_foot": "left"}, XgoduckBallKickLeftRlCfg),
    ("Mjlab-Roulade-Flat-XgoDuck", make_xgoduck_roulade_env_cfg, {}, XgoduckRouladeRlCfg),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_factory(**_kwargs),
        play_env_cfg=_factory(play=True, **_kwargs),
        rl_cfg=_runner_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )


from .xgoduck_velocity_swizzle_env_cfg import (
    XgoduckSwizzleRlCfg,
    make_xgoduck_velocity_swizzle_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-XgoDuck",
    env_cfg=make_xgoduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_xgoduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=XgoduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)


# Dedicated recovery on the latest four-passive-wheel XgoDuck model.
from .xgoduck_roller_standup_env_cfg import make_xgoduck_roller_standup_env_cfg

XgoduckRollerStandUpRlCfg = replace(
    XgoduckStandUpRlCfg,
    experiment_name="xgoduck_roller_standup",
    run_name="xgoduck_roller_standup",
)
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-XgoDuck",
    env_cfg=make_xgoduck_roller_standup_env_cfg(),
    play_env_cfg=make_xgoduck_roller_standup_env_cfg(play=True),
    rl_cfg=XgoduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)




# XgoDuck VelStand (from pollen-robotics/microduck_rl): walking, getting up after a fall and body pose (standing
# z/roll/pitch) in one policy. MicroDuck's VelStand config + XgoDuck's walking setup on the full-collision get-up model
# (as StandUp), standing heights shifted to XgoDuck's, and our own checkpoints in the teacher roles (MicroDuck's are
# trained on another body):
#   warm start + walk anchor: Velocity-Flat model_5000 (2026-12-16_00-16-34_xgoduck), head yaw trained to ±1.40
#   stand teacher (fallen frames): StandUp model_8000 (2026-12-15_16-30-20_xgoduck)
# Both are 61-D obs -> 14 actions with a 512-256-128 actor, the VelStand layout. Override the paths with
# XGODUCK_VELSTAND_WALK_ANCHOR / XGODUCK_VELSTAND_STAND_TEACHER (relative to the repo root, where training runs).
# Warm start: MICRODUCK_WARM_START=1 and --agent.resume from the walk checkpoint (counters restart at 0).
from .microduck_velstand_env_cfg import (  # noqa: E402
    BODY_NOMINAL_Z as _MICRODUCK_VELSTAND_STAND_Z,
    TEACHER_MAX_HEAD_YAW_DEFAULT as _TEACHER_MAX_HEAD_YAW,
    drop_servo_impact_if_no_servo_geoms,
)

_XGODUCK_VELSTAND_WALK_ANCHOR = os.environ.get(
    "XGODUCK_VELSTAND_WALK_ANCHOR", "logs/rsl_rl/xgoduck_velocity/2026-12-16_00-16-34_xgoduck/model_5000.pt")
_XGODUCK_VELSTAND_STAND_TEACHER = os.environ.get(
    "XGODUCK_VELSTAND_STAND_TEACHER", "logs/rsl_rl/xgoduck_standup/2026-12-15_16-30-20_xgoduck/model_8000.pt")
# Lying spawn band (trunk z), measured (docker/rocm/velstand_spawn_heights.py, 384 robots dropped lying and settled
# 2 s at HOME, 2026-12-17): highest settled lying pose MicroDuck 0.0467 (face), XgoDuck 0.0615 (side). MicroDuck's band
# 0.05-0.09 starts just above its highest pose; shifted by the difference (+0.015) for XgoDuck.
_XGODUCK_VELSTAND_PRONE_Z = (0.065, 0.105)
# Sitting spawn band (used only with ENABLE_WIDE_SPAWNS): MicroDuck's 0.06-0.09 shifted by the measured sit heights
# (XGODUCK_SIT_Z 0.0859 vs MicroDuck SitStand SIT_Z 0.060).
from .microduck_sitstand_env_cfg import SIT_Z as _MICRODUCK_SIT_Z  # noqa: E402

_XGODUCK_VELSTAND_SIT_Z = (0.06 + XGODUCK_SIT_Z - _MICRODUCK_SIT_Z, 0.09 + XGODUCK_SIT_Z - _MICRODUCK_SIT_Z)


def _xgoduck_velstand_cfg(**kwargs):
    cfg = make_microduck_velstand_env_cfg(**kwargs)
    robot = deepcopy(XGODUCK_STANDUP_ROBOT_CFG)
    robot.collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    # VelStand keeps its own command mix (standing share for body control); walking ranges/rewards are XgoDuck's.
    cfg = _apply_xgoduck_walk(cfg, robot_cfg=robot, command_mix=False, **kwargs)

    # XgoDuck's centred air-time reward, kept at zero while fallen (VelStand's gate).
    from .xgoduck_walk_rewards import feet_air_time_centered_upright
    cfg.rewards["air_time"].func = feet_air_time_centered_upright

    dz = XGODUCK_STAND_Z - _MICRODUCK_VELSTAND_STAND_Z  # standing trunk z: XgoDuck 0.139 vs MicroDuck 0.116
    r = cfg.rewards
    r["head_pose_bias"].params["gate_height_low"] += dz
    r["head_pose_bias"].params["gate_height_high"] += dz
    r["height_progress"].params["ceiling"] += dz
    r["com_upward_velocity"].params["max_height"] += dz
    r["fallen_tax"].params["release_z_above"] += dz
    r["recovery_success"].params["up_z"] += dz
    if "body_pose_tracking" in r:
        r["body_pose_tracking"].params["nominal_height"] = XGODUCK_STAND_Z
    cfg.terminations["fallen_too_long"].params["gate_z_below"] += dz
    spawn = cfg.events["random_prone_init"].params
    spawn["prone_z_min"], spawn["prone_z_max"] = _XGODUCK_VELSTAND_PRONE_Z
    if spawn.get("sit_params"):
        spawn["sit_params"]["sitting_z_min"], spawn["sit_params"]["sitting_z_max"] = _XGODUCK_VELSTAND_SIT_Z
    # Contact-rich get-up: XgoDuck StandUp's solver budget.
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 200)
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50
    return drop_servo_impact_if_no_servo_geoms(cfg)


_vs_alg = MicroduckVelStandRlCfg.algorithm
_vs_bc = dict(_vs_alg.bc_cfg or {})
_vs_bc.update(
    checkpoint_path=_XGODUCK_VELSTAND_STAND_TEACHER, wandb_run_path=None, hf_checkpoint=None,
    anchor_checkpoint_path=_XGODUCK_VELSTAND_WALK_ANCHOR, anchor_wandb_run_path=None, anchor_hf_checkpoint=None,
    # The yaw remap is tuned to MicroDuck's alpha_walking turn-in-place dead zone; XgoDuck's walk is its own.
    anchor_yaw_remap=None,
    # Our teachers saw head yaw up to ±1.40 (walk) and HOME (stand); the head-yaw range is now ±2.96.
    max_teacher_head_yaw=_TEACHER_MAX_HEAD_YAW,
    # The StandUp teacher held its head at HOME (normalizer std 0 on head_command[51:55]): it sees HOME, as trained.
    expert_zero_cols=(51, 52, 53, 54),
)
XgoduckVelStandRlCfg = replace(
    MicroduckVelStandRlCfg,
    algorithm=replace(_vs_alg, bc_cfg=_vs_bc),
    logger="tensorboard",
    experiment_name="xgoduck_velstand",
    run_name="xgoduck",
    upload_model=False,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-XgoDuck",
    env_cfg=_xgoduck_velstand_cfg(),
    play_env_cfg=_xgoduck_velstand_cfg(play=True),
    rl_cfg=XgoduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)


from mjlab_microduck.play_hook import maybe_inject_latest_checkpoint

# After all task ids are registered: `play TASK` with no checkpoint flag
# picks the latest local model_*.pt. Explicit wandb/file flags still win.
maybe_inject_latest_checkpoint()
