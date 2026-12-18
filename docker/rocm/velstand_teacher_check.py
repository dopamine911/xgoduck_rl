"""XgoDuck VelStand teacher checks: (1) HOME pose, action scale/offset and actuator settings of the envs the teachers
were trained in vs VelStand's; (2) each teacher's observation normalizer on the command columns (48-61) vs VelStand's
command ranges; (3) the head bodies VelStand's head-impact sensor covers.
  python docker/rocm/velstand_teacher_check.py"""
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASKS = ("Mjlab-Velocity-Flat-XgoDuck", "Mjlab-StandUp-Flat-XgoDuck", "Mjlab-VelStand-Flat-XgoDuck")
info = {}
for t in TASKS:
    cfg = load_env_cfg(t); cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]; act = env.action_manager.get_term("joint_pos")
    servo = [i for i, n in enumerate(robot.joint_names) if not n.startswith("passive_")]
    a = cfg.scene.entities["robot"].articulation.actuators[0]
    info[t] = dict(names=[robot.joint_names[i] for i in servo],
                   home=robot.data.default_joint_pos[0, servo].cpu(),
                   scale=torch.as_tensor(act._scale).flatten()[:14].cpu() if torch.is_tensor(act._scale) else act._scale,
                   offset=act._offset[0].cpu() if torch.is_tensor(act._offset) else act._offset,
                   act=(type(a).__name__, getattr(a, "delay_min_lag", None), getattr(a, "delay_max_lag", None),
                        getattr(a, "kp", getattr(a, "stiffness", None))),
                   mass=float(robot.data.default_mass[0].sum()) if hasattr(robot.data, "default_mass") else None,
                   sensors=[s.name for s in cfg.scene.sensors])
    if t.startswith("Mjlab-VelStand"):
        for s in cfg.scene.sensors:
            if s.name == "head_ground_contact":
                pat = s.primary.pattern
                import re
                info["head_bodies"] = [b for b in robot.body_names if re.fullmatch(pat.strip("^$") if False else pat, b) or re.match(pat, b)]
        info["cmd"] = {k: (getattr(c, "ranges", None)) for k, c in cfg.commands.items()}
    env.close()
ref = info[TASKS[0]]
print("servo order equal:", all(info[t]["names"] == ref["names"] for t in TASKS))
for t in TASKS:
    d = info[t]
    print(f"== {t}: HOME max |diff vs walk| {float((d['home'] - ref['home']).abs().max()):.4f}; offset==HOME "
          f"{bool(torch.allclose(torch.as_tensor(d['offset']).flatten()[:14].float(), d['home'].float())) if torch.is_tensor(d['offset']) else d['offset']}; "
          f"scale {d['scale'] if not torch.is_tensor(d['scale']) else [round(float(x),3) for x in d['scale'].unique()]}; actuator {d['act']}")
    if t != TASKS[0]:
        diff = [(n, round(float(a), 3), round(float(b), 3)) for n, a, b in zip(d["names"], ref["home"], d["home"]) if abs(float(a - b)) > 1e-4]
        if diff:
            print("   HOME differs (joint, walk, this):", diff)
print("head-impact bodies on XgoDuck:", info.get("head_bodies"))
print("VelStand command ranges:", {k: v for k, v in info["cmd"].items()})
bc = load_rl_cfg("Mjlab-VelStand-Flat-XgoDuck").algorithm.bc_cfg
for label, path in (("walk anchor", bc["anchor_checkpoint_path"]), ("stand teacher", bc["checkpoint_path"])):
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    keys = [k for k in sd if "normalizer" in k or "obs_norm" in k]
    mean = next((sd[k] for k in keys if k.endswith("_mean") or k.endswith(".mean")), None)
    std = next((sd[k] for k in keys if k.endswith("_std") or k.endswith(".std")), None)
    var = next((sd[k] for k in keys if k.endswith("_var") or k.endswith(".var")), None)
    if std is None and var is not None:
        std = var.clamp(min=0).sqrt()
    print(f"== {label} normalizer keys {keys}")
    if std is not None:
        std = std.flatten(); mean = mean.flatten()
        for name, sl in (("twist[48:51]", slice(48, 51)), ("head[51:55]", slice(51, 55)), ("body[55:61]", slice(55, 61))):
            print(f"   {name}: std {[round(float(x), 4) for x in std[sl]]}  mean {[round(float(x), 4) for x in mean[sl]]}")
