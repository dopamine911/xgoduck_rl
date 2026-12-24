"""XGO-Duck head ToF sensor (ST VL53L5CX, 8 x 8 zones) for Velocity tasks: ray pattern and observation.

Hardware facts (2026-12-24):
- ST VL53L5CX: 45 x 45 deg field of view (63 deg diagonal), 8 x 8 zones, up to ~3.5 m in 8 x 8 mode, max 15 Hz in
  8 x 8 (ST datasheet DS13754 / UM2884).
- LuwuDynamics xgoduck_runtime_arduino 0.3.10 (docs/tof.md): STM32 runs it at 8 x 8 and 5 frames/s; a zone counts
  only with a detected target, positive distance and status 5 or 9 and a frame at most 1 s old; others are empty.
  The forward-avoidance feature uses the minimum of the central 4 x 4 zones.
- Mounted in the head housing (wiki duck-guide-06 step 30). The robot model's `tof` site (child of jaw_soft) looks
  along its local -z, which is straight forward and level at the walking HOME pose (neck and head pitch +-20 deg
  cancel); sensor height 0.245 m. The real mounting angle is not documented: XGODUCK_TOF_PITCH tilts the rays down.

Zone order of the observation (64 values): index = row * 8 + col, row 0 = lowest rays (towards the ground),
col 0 = the robot's left (from local +y = world up and local +x = world -y at HOME). A runtime feeding a real
sensor must reorder its zones to match, which depends on how the module is mounted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.sensor import PinholeCameraPatternCfg

# Zone centres of 8 zones over 45 deg: outermost centres at +-(7/8) of the half-angle tangent.
ZONE_FOVY_DEG = 2.0 * math.degrees(math.atan(math.tan(math.radians(22.5)) * 7.0 / 8.0))


@dataclass
class ToFPatternCfg(PinholeCameraPatternCfg):
    """8 x 8 rays through the VL53L5CX zone centres, tilted down by pitch_deg about the sensor's left-right axis."""

    pitch_deg: float = 0.0

    def generate_rays(self, mj_model, device):
        offsets, d = super().generate_rays(mj_model, device)
        # Camera convention: -z forward, +y = image vertical; on the tof site local +y is world up at HOME,
        # so tilting down turns the forward axis towards local -y.
        phi = -math.radians(self.pitch_deg)
        c, s = math.cos(phi), math.sin(phi)
        y = d[:, 1] * c - d[:, 2] * s
        z = d[:, 1] * s + d[:, 2] * c
        d = torch.stack([d[:, 0], y, z], dim=1)
        return offsets, d / d.norm(dim=1, keepdim=True)


class tof_zones:
    """ToF observation: 64 distances / clip, sampled at the sensor's frame rate and held in between.

    Each environment gets a random frame phase; a reset takes a fresh frame. Per frame: misses and zones beyond
    `clip` read `clip`; Gaussian noise (noise_frac * distance + noise_abs); each zone is invalid with probability
    `dropout` and then reads `clip` (an empty zone on the robot should be fed the same way).
    """

    def __init__(self, cfg, env):
        p = cfg.params
        self.period = max(1, int(p.get("period_steps", 10)))
        n, dev = env.num_envs, env.device
        self.phase = torch.randint(0, self.period, (n,), device=dev)
        self.buf = None

    def reset(self, env_ids=None):
        if self.buf is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        self.phase[env_ids] = torch.randint(0, self.period, self.phase[env_ids].shape, device=self.phase.device)

    def __call__(self, env, sensor_name: str, clip: float = 1.5, period_steps: int = 10, noise_frac: float = 0.03,
                 noise_abs: float = 0.005, dropout: float = 0.05):
        d = env.scene[sensor_name].data.distances
        d = torch.where(d < 0, torch.full_like(d, clip), d).clamp(max=clip)
        if noise_frac or noise_abs:
            d = d + torch.randn_like(d) * (noise_frac * d + noise_abs)
        if dropout:
            d = torch.where(torch.rand_like(d) < dropout, torch.full_like(d, clip), d)
        d = d.clamp(0.0, clip) / clip
        if self.buf is None or self.buf.shape != d.shape:
            self.buf = d.clone()
        step = env.episode_length_buf
        refresh = ((step + self.phase) % self.period == 0) | (step == 0)
        self.buf[refresh] = d[refresh]
        return self.buf.clone()
