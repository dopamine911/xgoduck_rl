"""Pyramid slope built from solid convex shapes instead of a heightfield.

Why (2026-12-17, docker/rocm/slope_diag.py and the hfield_normals repro in the AMD README): on a MuJoCo heightfield a
foot gets contacts from the heightfield's triangular prisms, and some of them come off a prism's side wall: on a
perfectly FLAT heightfield 1-2% of foot contacts point more than 8 degrees away from vertical (a plane: 0%), and the
walking policy tips over (6-8% of robots in 20 s, 0% on the flat plane). Same in MuJoCo C 3.10 and MuJoCo Warp, mesh or
box feet, worse on finer grids. So half of the "hard slope" falls were heightfield contacts, not slope.

This terrain has the same parameters as mjlab's HfPyramidSlopedTerrainCfg (slope_range = rise per run, platform_width)
and a flat top platform (a box) with four sloped faces, each a convex block (trapezoid top, down to the floor). The
heightfield version is a curved tent whose steepest gradient equals `slope`; here every face has that gradient, so it
is somewhat harder on average.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class BoxPyramidSlopedTerrainCfg(SubTerrainCfg):
    slope_range: tuple[float, float] = (0.0, 0.1)
    platform_width: float = 2.0
    floor_depth: float = 0.5
    inverted: bool = False  # accepted for interface parity; only False is built

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        assert not self.inverted, "BoxPyramidSlopedTerrainCfg builds raised pyramids only"
        body = spec.body("terrain")
        slope = self.slope_range[0] + difficulty * (self.slope_range[1] - self.slope_range[0])
        cx, cy = self.size[0] / 2, self.size[1] / 2
        hx, hy, pw = self.size[0] / 2, self.size[1] / 2, self.platform_width / 2
        top = slope * min(hx - pw, hy - pw)
        bot = -self.floor_depth
        geoms = []
        uid = rng.integers(int(1e9))
        platform = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(pw, pw, (top - bot) / 2),
                                 pos=(cx, cy, (top + bot) / 2))
        geoms.append(TerrainGeometry(geom=platform, color=(0.45, 0.6, 0.45, 1.0)))
        # Each face: inner edge on the platform rim at height `top`, outer edge on the tile rim at height
        # top - slope * (distance) (0 for a square tile). Corners in tile coordinates, counter-clockwise from above.
        faces = {
            "px": [(cx + pw, cy - pw), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx + pw, cy + pw)],
            "nx": [(cx - pw, cy + pw), (cx - hx, cy + hy), (cx - hx, cy - hy), (cx - pw, cy - pw)],
            "py": [(cx + pw, cy + pw), (cx + hx, cy + hy), (cx - hx, cy + hy), (cx - pw, cy + pw)],
            "ny": [(cx - pw, cy - pw), (cx - hx, cy - hy), (cx + hx, cy - hy), (cx + pw, cy - pw)],
        }
        for name, quad in faces.items():
            def z(p):
                d = max(abs(p[0] - cx), abs(p[1] - cy))  # distance from the centre along this face's axis
                return top - slope * (d - pw)
            verts = [[x, y, bot] for x, y in quad] + [[x, y, z((x, y))] for x, y in quad]
            # 0-3 bottom, 4-7 top (same order); MuJoCo takes the convex hull for collisions.
            fc = [4, 5, 6, 4, 6, 7, 0, 3, 2, 0, 2, 1, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
            mesh = spec.add_mesh(name=f"boxslope_{name}_{uid}", uservert=np.array(verts).flatten().tolist(), userface=fc)
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=(0, 0, 0))
            geoms.append(TerrainGeometry(geom=g, color=(0.45, 0.6, 0.45, 1.0)))
        return TerrainOutput(origin=np.array([cx, cy, top]), geometries=geoms)
