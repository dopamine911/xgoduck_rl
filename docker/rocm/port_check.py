"""Checks for the microduck_rl port on the XgoDuck tasks: which joints the soft joint-limit penalty
(dof_pos_limits) covers after resolution, the final head-yaw command range, and the kick weights.
  python docker/rocm/port_check.py [task ...]"""
import sys
import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv

TASKS = sys.argv[1:] or ["Mjlab-Velocity-Flat-XgoDuck", "Mjlab-Velocity-Rough-XgoDuck",
                         "Mjlab-SitStand-Flat-XgoDuck", "Mjlab-BallKick-Flat-XgoDuck"]
for t in TASKS:
    cfg = load_env_cfg(t)
    cfg.scene.num_envs = 4
    stages = cfg.curriculum["head_pose_range"].params["range_stages"] if "head_pose_range" in cfg.curriculum else []
    yaw = f"final head_yaw {stages[-1]['ranges'][2]} from iteration {stages[-1]['step'] // 24}" if stages else "no head-pose curriculum"
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]
    term = env.reward_manager.get_term_cfg("dof_pos_limits") if "dof_pos_limits" in env.reward_manager.active_terms else None
    print(f"== {t}: {yaw}")
    if term is not None:
        ac = term.params["asset_cfg"]
        covered = list(ac.joint_names) if isinstance(ac.joint_names, (list, tuple)) else ac.joint_names
        left_out = [n for n in robot.joint_names if n not in covered]
        print(f"   dof_pos_limits weight {term.weight}: covers {len(covered)} of {len(robot.joint_names)} joints; left out: {left_out}")
    if "Kick" in t:
        for k in ("ball_forward_velocity", "ball_speed_overshoot", "body_ang_vel", "action_rate_l2"):
            if k in env.reward_manager.active_terms:
                print(f"   {k}: weight {env.reward_manager.get_term_cfg(k).weight}")
    env.close()
