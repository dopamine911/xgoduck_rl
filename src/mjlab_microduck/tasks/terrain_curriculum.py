"""Per-robot terrain curriculum sized for a small, slow robot.

mjlab's ``terrain_levels_vel`` promotes a robot that ends an episode more than half a tile (4 m) from its spawn. XgoDuck
walks at <= 0.4 m/s with turning commands, so it never got there and every robot sank to the easiest row (2026-12-15/16,
6,915 iterations at level 0). This rule judges a robot on what it was asked to do instead:

- move up: the episode ran to the time limit (no fall) and the mean velocity-tracking error was below ``promote_error``
- move down: the episode ended early (fell, or another termination)
- otherwise: stay

So each robot moves between "slightly too hard" and "manageable" around its own ability. Used by Velocity-Rough when
XGODUCK_ROUGH_TERRAIN=curriculum (ordered rows, one column per terrain type).
"""

from __future__ import annotations

import torch


def terrain_levels_robot(env, env_ids: torch.Tensor, command_name: str = "twist",
                         promote_error: float = 0.15, shuffle_types: bool = False) -> dict[str, torch.Tensor]:
    """shuffle_types: after moving levels, give each reset robot a new terrain type drawn with the sub-terrain
    proportions (its level stays). Without it a robot keeps one type for good; with plain ordered rows that made the
    slope robots sit low and the policy lose hard slopes (2026-12-16: hard slope falls 14.8% -> 21.5%)."""
    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_origins is None or len(env_ids) == 0:
        return {}
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf[env_ids].clamp(min=1).float()
    # error_vel_xy is summed per step / (resampling period in steps); back to a mean per step over the episode
    period_steps = term.cfg.resampling_time_range[1] / env.step_dt
    mean_err = term.metrics["error_vel_xy"][env_ids] * period_steps / steps
    ended_early = env.termination_manager.terminated[env_ids]
    timed_out = env.termination_manager.time_outs[env_ids] & ~ended_early
    move_up = timed_out & (mean_err < promote_error)
    move_down = ended_early
    terrain.update_env_origins(env_ids, move_up, move_down)
    if shuffle_types:
        subs = terrain.cfg.terrain_generator.sub_terrains.values()
        props = torch.tensor([s.proportion for s in subs], dtype=torch.float, device=terrain.terrain_types.device)
        new_types = torch.multinomial(props / props.sum(), len(env_ids), replacement=True)
        terrain.terrain_types[env_ids] = new_types.to(terrain.terrain_types.dtype)
        terrain.env_origins[env_ids] = terrain.terrain_origins[terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]]

    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max(),
           "promoted": move_up.float().mean(), "demoted": move_down.float().mean()}
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    if terrain.terrain_origins.shape[1] == len(names):
        for i, name in enumerate(names):
            mask = terrain.terrain_types == i
            if bool(mask.any()):
                out[name] = levels[mask].mean()
    return out
