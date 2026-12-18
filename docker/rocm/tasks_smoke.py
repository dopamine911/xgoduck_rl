"""Exit status 1 on any failure. Build every XgoDuck task's training env and step it with random actions (catches API breaks, e.g. after a
mjlab patch). python docker/rocm/tasks_smoke.py [envs=64] [steps=100]"""
import os
import sys
import traceback

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg

envs = int(sys.argv[1]) if len(sys.argv) > 1 else 64
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
bad = 0
pattern = os.environ.get("SMOKE_TASKS", "XgoDuck")  # substring filter; e.g. SMOKE_TASKS=VelStand
tasks = sorted(t for t in list_tasks() if pattern in t)
if not tasks:
    print(f"FAIL no task matches {pattern!r}", flush=True)
    sys.exit(1)
for task in tasks:
    try:
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = envs
        cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        env.reset()
        n = env.action_manager.total_action_dim
        resets = 0
        for _ in range(steps):
            *_, terminated, truncated, _ = env.step(torch.empty(envs, n, device="cuda:0").uniform_(-1, 1))
            resets += int((terminated | truncated).sum())
        obs_ok = all(bool(torch.isfinite(v).all()) for v in env.obs_buf.values() if isinstance(v, torch.Tensor))
        if obs_ok:
            print(f"OK   {task}: {steps} steps, {resets} resets, obs finite True", flush=True)
        else:
            bad += 1
            print(f"FAIL {task}: {steps} steps, {resets} resets, non-finite observations", flush=True)
        env.close()
        del env
        torch.cuda.empty_cache()
    except Exception as e:
        bad += 1
        print(f"FAIL {task}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        traceback.print_exc(limit=3)
print(f"ALL OK ({len(tasks)} tasks)" if not bad else f"{bad} of {len(tasks)} FAILED")
sys.exit(1 if bad else 0)  # exit status for scripts: nonzero on any failure (exception or non-finite observations)
