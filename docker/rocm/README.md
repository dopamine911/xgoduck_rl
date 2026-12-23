# XgoDuck on AMD GPUs (ROCm)

Training xgoduck_rl on an AMD Radeon AI PRO R9700 (gfx1201, 32 GB) instead of a CUDA GPU. Everything runs in a Docker
image; the project's own code is unchanged except for a few fixes listed below, which also apply on NVIDIA.

Status (2026-12-16): StandUp-Flat, Velocity-Flat and Velocity-Rough train on one R9700. StandUp reaches the task's
target (trunk 0.138 m vs `XGODUCK_STAND_Z` 0.139 m, 512/512 robots up in 2.4 s); walking tracks velocity and turn
commands; both export to ONNX and match their checkpoints (max action difference < 2e-6).

Velocity-Rough experiments, results and the current best policy (2026-12-23): [RESULTS.md](RESULTS.md).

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
## Ported from pollen-robotics/microduck_rl (2026-12-17, branch `microduck-port`, merged 2026-12-18)

xgoduck copied microduck_rl's files on 2026-09-22 (no shared history); these later upstream changes were cherry-picked
or ported by hand. The mouth (MicroDuck's 2026-12 15th servo), its new CAD model and metal-gear servos do not apply.

- **Sit/stand**: seated fall-back hardening, refuse-to-sit fix, head yaw over its full ±170° (`sitstand_bench.py`).
- **Head yaw ±170°** in Velocity too (was ±80° on a wrong ±90° assumption; MicroDuck walked backward past ~90°), and
  out of the joint-limit penalty (`xgoduck_physics.py` keeps that). **Changes Velocity training**: compare before
  resuming the Rough experiments on this branch.
- **Ball kick K-1/K-2**: target ball speed 0.8 m/s with an overshoot cost (2x the kick weight), smoother swing, random
  head start (`kick_bench.py`). XgoDuck keeps its 2/3 kick weight as a ratio.
- **VelStand** (`Mjlab-VelStand-Flat-XgoDuck`): walking, getting up and standing body pose in one policy, taught by our
  own checkpoints (walk anchor Velocity-Flat model_5000, stand teacher StandUp model_8000). Train with a warm start:

  ```bash
  mkdir -p logs/rsl_rl/xgoduck_velstand/warmstart-walk5000
  cp logs/rsl_rl/xgoduck_velocity/2026-12-16_00-16-34_xgoduck/model_5000.pt logs/rsl_rl/xgoduck_velstand/warmstart-walk5000/
  MICRODUCK_WARM_START=1 docker/rocm/train.sh Mjlab-VelStand-Flat-XgoDuck --agent.resume True \
      --agent.load-run warmstart-walk5000 --agent.load-checkpoint model_5000.pt
  ```
  Warm start sets every curriculum to its final stage (upstream), so head yaw is ±170° from the start and about half
  the frames are beyond what the teachers saw (those are left to RL). Lying spawn heights measured with
  `velstand_spawn_heights.py`. No servo-housing impact cost (XgoDuck has no XL330 housings).
  Teachers checked (`velstand_teacher_check.py`, `velstand_teacher_rollout.py`, 512 robots): same HOME, action scale
  and actuators as the envs they were trained in; the walk anchor falls 0.4% in 20 s in VelStand's env (0.6% in its
  own); the StandUp teacher gets 100% up from VelStand's lying spawns (p90 0.58 s). It held its head at HOME in
  training (normalizer std 0 there), so it is given a zero head command (`expert_zero_cols`).
- **Pickup detector** (sim parts): `pickup_datagen.py --robot xgoduck --policy <VelStand ONNX>`, `pickup_train.py`.
- **BAM** friction fix (Rhoban/bam 7aa9bb8), on `amd-rocm`.

Side effects to know: the spawn helpers now add the tile height on rough terrain. Of the XgoDuck tasks only
SitStand-Rough spawns through them on rough ground (its robots now start on their tile, not at an absolute height;
flat tasks are unaffected: tile height 0); SitStand's new backward tips use MicroDuck's strength
(2-4 rad/s at full), untested on XgoDuck. All other XgoDuck task configs are unchanged (StandUp, GroundPick, Roulade,
RollerStandUp, Swizzle compared field by field).

Not ported: `infer_policy.py`'s BAM command delay and the pickup CPU demo (both need upstream's newer CPU playback;
our playback tools run the training env, which applies each task's delay), the robot-daemon pickup harness.
`port_check.py` prints the penalty joints, head-yaw range and kick weights per task.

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
