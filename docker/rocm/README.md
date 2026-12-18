# XgoDuck on AMD GPUs (ROCm)

Training xgoduck_rl on an AMD Radeon AI PRO R9700 (gfx1201, 32 GB) instead of a CUDA GPU. Everything runs in a Docker
image; the project's own code is unchanged except for a few fixes listed below, which also apply on NVIDIA.

Status (2026-12-16): StandUp-Flat, Velocity-Flat and Velocity-Rough train on one R9700. StandUp reaches the task's
target (trunk 0.138 m vs `XGODUCK_STAND_Z` 0.139 m, 512/512 robots up in 2.4 s); walking tracks velocity and turn
commands; both export to ONNX and match their checkpoints (max action difference < 2e-6).

## Stack

| | This image (`Dockerfile.rocm10`, used for training) | First port (`Dockerfile`) | uv.lock |
|---|---|---|---|
| ROCm | 10.2 (AMD's pip packages) | 7.2 (system) | CUDA |
| PyTorch | 2.15.0+rocm10.2 | 2.9.1+rocm7.2 | 2.9.1 |
| Warp | AMD-Ecosystem/warp 1.16.1+rocm10.2.amd0 (release wheel) | same tag, built here (2 h) with a 2-line patch | 1.12.0 |
| MuJoCo Warp | AMD-Ecosystem/mujoco_warp `perf/fused-newton-iteration` 829e529c | AMD-Ecosystem/mujoco_warp `amd-integration` 6b6f5c9a + 1-line patch | 3.8.1 |
| mjlab | 1.3.0 | 1.3.0 | 1.3.0 |

```bash
docker build -t xgoduck-rocm10:0.2 -f docker/rocm/Dockerfile.rocm10 .
docker/rocm/train.sh Mjlab-StandUp-Flat-XgoDuck          # one GPU; CARD=<HIP device>, ENVS=4096, NJMAX=512
docker/rocm/train.sh Mjlab-Velocity-Flat-XgoDuck --agent.max-iterations 5000
```

`train.sh` sets the options below; its header explains each one.

## Speed (Velocity-Flat, 4,096 envs, one R9700)

| Change | Steps/s | Physics |
|---|---|---|
| First working port (ROCm 7.2, sparse, defaults) | 11,583 | — |
| `--env.sim.mujoco.jacobian dense` (backlash robot nv 34 > "auto"'s sparse cut-off 32) | 17,273 | same (`jacobian_check.py`) |
| BAM: friction zeros spread over DOFs (no atomic hotspot) | 19,419 | same sums |
| ROCm 10.2 + torch 2.15 (learning 0.51 → 0.14 s) and the perf branch | 22,486 | same (`physics_snapshot.py`, 530 MuJoCo Warp tests) |
| Terrain debug sites off (backport of mjlab #945: 4,103 → 7 sites) | 25,211 | no physical effect |
| `--env.sim.njmax 512` (measured use ≤ 64 flat, ≤ 114 rough; `nefc_probe.py`) | 27,075 | same, 0 overflows |
| Sequential line search + fused Newton solver in 64-lane mode | 33,166 | trajectories differ (different line search) |

Training quality checked against the original settings: same reward and episode length after 200 iterations. For
comparison, a MicroDuck paper reports ~68,000 steps/s on an RTX 5090 (arXiv 2611.39991).

## Fixes in this repository (apply on any GPU)

- `vendor/bam/bam/mjlab.py`: zero friction contributions spread over the DOFs instead of all into DOF 0 (same result).
- `src/mjlab_microduck/mjlab_backports.py`: mjlab #945 backport, terrain debug sites only with
  `XGODUCK_TERRAIN_DEBUG_VIS=1`.
- `src/mjlab_microduck/tasks/__init__.py`, Velocity-Rough: random terrain as upstream MicroDuck. Ordered rows
  (`curriculum=True`) left every robot on the easiest row: mjlab promotes at > 4 m from the spawn in one 20 s episode,
  out of reach at ≤ 0.4 m/s with turning. Random mode at 10 × 4 tiles (10 × 20 = 21,372 geoms filled a 32 GB card).
- `src/mjlab_microduck/amd_graphs.py`: decides mjlab's GPU-graph check on HIP (mjlab 1.3.0's reads `wp.context`, gone
  in Warp 1.16). Graphs stay off: the fork's capture paths fail or change the physics, and replay was slower.

- `docker/rocm/mjlab-1.3.0-reset-fixes.patch` (image 0.4): mjlab 1.6.0's partial-reset fixes (#1139, #1141, #1140,
  #1148, #1145) cherry-picked onto the pinned mjlab 1.3.0: a partial reset no longer advances other envs' commands,
  observation history or interval-event timers, and auto-reset equals an explicit reset(). 17 of the 19 tests those
  commits added pass (the 2 others test a motion-tracking refresh from mjlab 1.5, left out). xgoduck's command terms
  take the new `env_ids` argument; `tasks_smoke.py` builds and steps all 13 XgoDuck tasks.

## Heightfield slopes trip walking feet (any GPU, also MuJoCo C)

On a MuJoCo heightfield a foot collides with the field's triangular prisms, and some contacts come off a prism's side
wall: on a perfectly flat heightfield 6-9% of random just-touching foot poses get a contact tilted more than 25 degrees
(a plane: none), in MuJoCo C 3.10 and MuJoCo Warp, with the mesh foot or a box foot, and worse on finer grids
(`hfield_normals.py`). The walking policy tips over on them: E9's policy falls 7.6% on easy and 15.5% on hard heightfield
slopes, 6-8% on a flat heightfield, but 0.0% / 0.8% on the same slopes built from solid blocks (`slope_diag.py`).
Velocity-Rough's pyramid slopes are the only heightfield terrain. `XGODUCK_SLOPE_TERRAIN=box` builds them from convex
blocks instead (`box_slope_terrain.py`; same slope_range and platform, every face at the full gradient).

## Known issues (AMD forks)

- AMD-Ecosystem/warp v1.16.1-amd0 does not compile for gfx1201 with ROCm 7.2's compiler (both WMMA builtin families
  report present): `warp-rocm72-gfx12-wmma.patch`. Not needed with the ROCm 10.2 wheel.
- The perf branch's fused solver and wavefront Cholesky assume 64-lane wavefronts (MI300); on RDNA's default 32 lanes
  they give NaN. Workaround: `HIPRTC_COMPILE_OPTIONS_APPEND=-mwavefrontsize64` (every kernel in 64-lane mode).
- The perf branch's launch cache keeps the arrays of every recorded launch alive; `set_const_0` makes fresh temporaries
  per call, so with frequent resets the memory pool grows ~3 MB per env step. Workaround: `MJW_LAUNCH_CACHE=0`
  (no speed cost).
- MuJoCo Warp kernels print on device (hostcall), which needs PCIe atomics: a GPU behind an AMD B550 chipset switch
  (`AtomicOpsCap: Routing-`) cannot run them. Use a CPU-attached slot.

## Tools

`check.py` (devices, zero-copy, tasks, a step), `bench.sh` (throughput), `physics_snapshot.py`, `jacobian_check.py`,
`graph_check.py`, `hipgraph_check.py` (physics comparisons), `nefc_probe.py` (constraint rows), `mem_probe.py`,
`leak_probe.py` (memory growth and its source), `eval_standup.py`, `eval_rough.py` (falls per terrain type),
`curriculum_check.py`, `play_video.py` (headless video), `verify_onnx.py`, `exp.sh` + `phase-end.sh` (one Rough
experiment: resume, train, watch, evaluate, video; also on an APU with `CARD=0 MEMKIND=gtt`).
