# XgoDuck Velocity-Rough: experiment results (AMD ROCm)

Training XgoDuck to walk on rough ground (stairs, bumps, slopes) with the tools in this folder, on one AMD Radeon AI
PRO R9700 and one Ryzen AI Max+ 395 APU. This page collects what was tried, what was measured and what worked.
Setup and speed: [README.md](README.md).

Status 2026-12-30. Simulation only: no policy from this page has run on a real XgoDuck yet.

## Summary

**Best setting: yaw-only turn reward + training pushes 2.5x as strong, every 1 to 3 s** (`XGODUCK_YAW_ONLY=1
XGODUCK_PUSH_SCALE=2.5 XGODUCK_PUSH_INTERVAL=1,3`). Mean of three training seeds against the previous setup:

| | Previous setup | Best setting |
|---|---|---|
| Falls on hard ground (stairs + bumps + slopes, %) | 9.7 | **2.7** |
| Falls on hard ground with training pushes on | 15.5 | **3.65** |
| Forward speed reached (share of the command) | ~81% | ~77% |
| Turn rate reached, slow / fast turn commands | ~38% / ~38% | **~62% / ~69%** |

All three seeds agree (2.3 to 3.1 falls). The policy passes every check for shortcuts below: it walks and turns on hard
ground and while being pushed, and with no turn commands at all it falls 3.3% against 11.2% for the previous policy.

Exported policy: `xgoduck_rough_yawonly_push25int13_model_6499.onnx` (seed 7 run; checked against its checkpoint with
`verify_onnx.py`, max action difference 6e-7). It has the same inputs, outputs, joint order, home pose and network
size as the `xgoduck_walk.onnx` shipped with LuwuDynamics' xgoduck_runtime_arduino 0.3.10, so it can replace it
without changes (see [Deployment notes](#deployment-notes)).

The main finding behind it: the default turn reward paid the robot for **not walking** (below). Fixing that one term
let strong pushes cut falls without the robot giving up turning, which every earlier attempt did.

## Release candidate rc1 (2026-12-30)

The from-zero seed-42 policy (both stages with the best setting: yaw-only turn reward, 2.5x pushes every 1-3 s), chosen
as release candidate. ONNX sha256 `cfca6d37f2dc7495202e70122b8e004e49c3558c71b1f438e8962bac041a0ec4` (checkpoint
`e5a41eb2351d6f71f9e3112fba764a35fcff46fcd59fd5df6f0cc1f089123be6`, xgoduck_rl `9e49549`). Same metadata as the shipped
`xgoduck_walk.onnx` (joint names, home pose, observation names, action scale, input [1, 61], output [1, 14]).

| | rc1 | Shipped walk |
|---|---|---|
| Falls, hard ground / with pushes / with runtime processing | 2.7 / 3.2 / 3.2 | 37.7 / - / 52.1 |
| Falls with no turn commands | 4.2 | - |
| Walk 0.1 / 0.2 m/s; walk 0.2 + turn 0.5 rad/s (flat, runtime processing) | 69% / 88%; 85% / 84% | 88% / 82%; 81% / 89% |
| Turn on the spot 0.3 / +-0.5 / 1.0 rad/s | -6% / 48-65% / 73% | 41% / 76-78% / 87% |
| Fixed command delay 15 / 30 / 40 ms (hard ground falls) | 2.5 / 14.5 / 51.7 | - |

Known limit: slow turns on the spot (the runtime's heading hold uses up to 0.3 rad/s). Experiments to fix it
(slow-turn practice `XGODUCK_INDEP_MIN_FRAC`, a start from the shipped weights `onnx_to_ckpt.py`, gentler pushes when
still `XGODUCK_PUSH_STILL_SCALE`, two seeds each) did not make it reliable together with the strong pushes; scored with
the training reward, turning on the spot pays more than standing (`sim2sim_eval.py EVAL_REWARDS=1`), so this is a
learning gap, not a reward shortcut.

### Falls and getting up (rc1)

`recovery_eval.py`: rc1 walks, shoves every 8 s knock it over, and the runtime's rules switch to a get-up policy and
back (pitch > 55 or roll > 35 deg for 0.15 s; upright < 15 deg for 1 s), with the runtime's processing. It uses the get-up
tasks' robot model, where every link collides: the walking model lets the legs pass through the ground, so no
get-up can push on them there. 40 s, 512 robots, hard ground:

| Get-up policy | Flat | Stairs | Bumps | Slopes | Back to walking p50 / p90 |
|---|---|---|---|---|---|
| Shipped `xgoduck_getup.onnx` | 99.8% | 98.8% | 98.9% | 99.8% | 2.0-2.1 / 2.6-3.0 s |
| VelStand model_2999 (this repo) | 99.8% | 99.2% | 99.4% | 99.3% | 1.7-1.8 / 2.4-2.7 s |

Walking alone with full leg collisions (no shoves, random commands, 40 s): 0 / 28-30 / 26-34 / 2 falls per 512
robots on flat / stairs / bumps / slopes, against 21 / 34 on stairs / bumps in the walking model. Leg collisions cost
rc1 little, and a get-up for rough ground needs no new training.

### Robustness, slow turns, sidestepping (2027-01-01)

Physics stress on rc1 (`sim2sim_eval.py` PERTURB_*, runtime processing on, hard ground, falls of 300): baseline 3.3;
trunk mass +10 / +20% 3.6 / 3.2; servo friction x0.7 / x1.6 3.4 / 3.6; armature x1.5 7.4; servo gain 3.5 / 6.5 (training
fixed at 5) 8.3 / 4.9 (walking 42% at 3.5); centre of mass +4 cm forward / back / sideways 28.4 / 23.8 / 32.9; combined
(mass +15%, CoM -3 cm, friction x1.5, gain 4) 35.1. Training moves the centre of mass +-1.5 cm (com_range curriculum on
randomize_com; the startup base_com selects no body).

Training from rc1 with one robustness change at a time (seed 42; falls / walking on random commands / stress CoM
+4 cm forward and sideways / combined):

| Added in training | Falls | Walking | CoM fwd / side | Combined |
|---|---|---|---|---|
| none (rc1) | 2.7 | 75-76% | 28.4 / 32.9 | 35.1 |
| CoM +-3 cm (`XGODUCK_COM_RANGE=0.03`) | 2.5 | 75% | 8.4 / 18.9 | 13.9 |
| + armature 0.8-1.4 | 2.1 | 68% | 8.2 / 15.8 | 13.7 |
| + servo gain 0.85-1.15 | 3.7 | 66% | 6.8 / 11.2 | 10.4 |
| CoM + armature + gain 0.7-1.3 | 4.7 | 61% | 5.3 / 9.1 | 9.0 |

Each change beyond the centre of mass costs walking speed. The CoM-only policy (checkpoint sha256 `e3bb0fad...`) is
the candidate for rc2. It falls less on real-use commands (walk 0.4 m/s 20.5 against 27.1) but walks 76% of a 0.2 m/s
command against rc1's 88%.

Slow turns on the spot: a 300-iteration stage with only turn-on-the-spot commands (`XGODUCK_TURN_ONLY=0.6`, flat, normal
pushes) taught them (0.3 rad/s 44%, 0.5 rad/s 72-73%, 1.0 rad/s 86%). 500 iterations back on rough ground with strong
pushes erased them again (0.3 rad/s -8%), also with gentler pushes for robots that stand or turn on the spot.
Sidestepping: a 300-iteration sidestep-only stage (`XGODUCK_FOCUS=0,0.3,0`) left it at 18-20% of the command, as for
the shipped policy. This looks like a limit of the model or the reward, not of practice.

## How results are measured

- **Training**: each experiment resumes the same Velocity-Rough checkpoint (5,000 iterations on random terrain,
  seed 42, 4,096 robots) and trains 1,500 more iterations with one change, on a curriculum of mixed terrain
  (`XGODUCK_ROUGH_TERRAIN=curriculum-mixed`). Slopes are built from solid blocks (`XGODUCK_SLOPE_TERRAIN=box`; heightfield
  slopes trip the feet, see README.md). `exp.sh` runs one experiment end to end and writes a manifest (settings,
  seed, image, commit, checkpoint hashes, results).
- **Falls** (`eval_rough.py`): 1,024 robots per terrain type for one 20 s episode on hard ground (difficulty 0.7-1.0),
  random velocity commands, no pushes; the share that fell (episode ended before the time limit) on stairs, bumps
  and slopes is added up. Three fixed eval seeds (`EVAL_SEED=1,2,3`), averaged. `EVAL_PUSH=1` keeps the training
  pushes (that run's strength); listed as "with pushes".
- **Command following**: share of the commanded forward speed (|vx| 0.15-0.45 m/s) and turn rate (|wz| 0.5-1.0 and
  1.25-1.6 rad/s) the robot actually reaches, sign-aware (`turn_diag.py` on flat ground; `eval_rough.py` reports the
  same shares on hard ground from the falls rollout).
- **Noise**: two training runs of the same settings differ by up to about 2 falls, and the eval itself is not exactly
  repeatable (the same checkpoint and eval seed gave 10.0, 10.3 and 12.0). Only means over seeds count; a setting is
  confirmed with two or three training seeds (`--agent.seed`).
- **Bars** a candidate must meet together: forward speed >= 75%, turning well above the previous 38-45%, and no
  more falls than the previous setup (9.7).

## Results

Means over training seeds (number of seeds in brackets). Falls: hard ground, sum of three terrain types, % of robots;
"pushed": same with training pushes on. Walk / turn: share of the command reached on flat ground.

| Setting | Falls | Pushed | Walk | Turn |
|---|---|---|---|---|
| **Terrain mix** (default pushes, default turn reward) | | | | |
| Baseline mix 20% stairs / 25% bumps / 50% slopes (3) | 14.3 | | | |
| 40 / 40 / 15 (2) | 10.9 | | | |
| **50 / 40 / 5 = previous setup** (3) | **9.7** | **15.5** | **~81%** | **~38%** |
| 60 / 30 / 5 (1), 45 / 45 / 5 (2) | 11.5, 12.0 | | | |
| Feet lifted to 3 cm (2) | 11.7 | | | |
| 6,144 robots (1); from scratch (1); smaller steps (1) | 13.4, 12.4, 9.9 | | | |
| **Stronger training pushes** (50/40 mix) | | | | |
| 1.5x (2), 2x (2), 2.5x (1) | 9.5, 9.4, 7.9 | 14.1, 13.6, 10.6 | 82-87% | 18%, 12%, 7% |
| 3x (3) | 7.2 | 9.7 | 81% | ~0% |
| 3.5x, 4x, 5x (1 each) | 9.0, 9.9, 12.2 | 13.5, 14.8, 19.2 | | |
| 3x, pushes every 1-3 s instead of 2-5 s (2) | 3.5 | 4.5 | 75% | 4-5% |
| Normal pushes every 1-3 s (2) | 10.3 | 14.9 | 81% | ~28% |
| **Turn reward weight** (default 3) | | | | |
| 3x every 1-3 s + turn weight 8 (1) / 12 (2) | 2.1 / 0.7 | 3.0 / 1.2 | 69-77% / 16-57% | 16-18% / 26-53% |
| Normal pushes + turn weight 4 (1) / 5 (3) / 8 (1) | 11.9 / 11.1 / 0.7 | 17.5 / 15.9 / 1.3 | 81% / 72% / 14% | 60% / 80% / 93% |
| **Reward shape: yaw-only turn reward** (`XGODUCK_YAW_ONLY=1`) | | | | |
| Yaw-only, normal pushes (3) | 10.8 | 16.1 | ~76% | ~84% |
| + roll/pitch-rate penalty -0.5 (2) | 9.85 | 13.9 | 71% | 87% |
| + that and speed kernel std 0.15 (2) | 11.2 | 17.1 | 75% | 82% |
| Yaw-only + 2.5x pushes (3) | 6.7 | 9.6 | ~80% | 63 / 67% |
| Yaw-only + 3x every 1-3 s (3) | 2.6 | 3.7 | ~73% | 43 / 62% |
| **Yaw-only + 2.5x every 1-3 s (3)** | **2.7** | **3.65** | **~77%** | **62 / 69%** |
| **Sensing the ground** (not deployable without a sensor) | | | | |
| Actor sees a 0.6 x 0.4 m height map (1) | stairs 1.6, bumps 3.4, slopes 29.8 | | | |
| Same, 30% slopes (1) | 10.7 | | | |
| Same + 3x pushes (1) | 16.0 | 21.3 | | |
| **Head ToF** (VL53L5CX 8 x 8 at 5 Hz, level, clip 3 m; `XGODUCK_TOF=1`) | | | | |
| Best setting + head ToF (2) | 2.87 (stairs 1.53) | 4.2 | ~73% | 51 / 65% |

Turn shares "a / b" are slow (0.5-1.0 rad/s) / fast (1.25-1.6 rad/s) commands.

## What the robot learned to exploit

Falls alone were the wrong target. Three times a result looked like a breakthrough and turned out to be the policy
doing less:

1. **Stronger pushes stopped turning.** 3x pushes every 1-3 s cut falls from 9.7 to 3.5, but the robots reached only
   0-5% of the commanded turn rate (previous setup ~38%). Even 1.5x pushes cut turning to 18%.
2. **A higher turn weight stopped walking.** Turn weight 12 brought turning back (26-53%) and falls to ~1, but the
   robots then walked at 16-57% of the commanded speed. Turn weight 8 on the previous setup: 0.7 falls, 93% turning,
   14% walking. Weights only moved the policy along one trade-off.
3. **The default turn reward pays for standing still.** `track_angular_velocity` (split-std variant) multiplies the
   yaw tracking term by a roll/pitch-rate factor `exp(-|w_xy|^2 / 0.5)`. Measured in the same rollout as the falls
   (`eval_rough.py`, `EVAL_REWARDS=1`): the factor averages 0.50 for the previous policy (walks 80%) but 0.90 for the
   policy that barely walks (E66), which also collects the most reward per step of all (9.0 against 8.7). Normal
   walking sway halves the turn reward, so the reward favours turning on the spot over walking and turning.

Other shape problems found the same way: almost every term is a positive bonus, so a robot that ignores its commands
still earns most of its reward while a fall loses all future reward; and the speed kernel
`exp(-err^2 / 0.22^2)` still pays 81% of the reward for standing still at a 0.1 m/s command and 44% at 0.2 m/s.

**Fix**: `XGODUCK_YAW_ONLY=1` makes the turn reward count yaw only (roll/pitch rate stays penalised by
`body_ang_vel`). Alone it doubles turning (38% to 84%, all three seeds) at about the same falls. With it, strong pushes
no longer cost turning, and pushing harder and more often finally cut falls while walking and turning hold.

## Checks for shortcuts

For each candidate: shares measured on hard ground from the same rollout as the falls, with and without pushes
(eval seed 1), and the falls with no turn commands at all (`EVAL_NO_TURN=1`, seeds 1-3), so a policy cannot look
good by avoiding turns.

| Policy | Walk / turn, hard ground | Same, pushed | Falls, no turn commands |
|---|---|---|---|
| Previous setup | 78% / 41% | 77% / 41% | 11.2 |
| Yaw-only + 2.5x (2 seeds) | 74-79% / 63-65% | 74-77% / 64-65% | 6.9-7.2 |
| Yaw-only + 3x every 1-3 s (1 seed) | 71% / 54% | 70% / 55% | 2.6 |
| Yaw-only + 2.5x every 1-3 s (3 seeds) | 73-76% / 62-65% | 72-77% / 63-66% | 2.9-3.9 |

## Deployment notes

Compared with LuwuDynamics/xgoduck_runtime_arduino 0.3.10 (`python/rl_core.py`, `python/policy.py`):

- **Interface matches**: 61 inputs (gyro 3, gravity 3, joint angles relative to home 14, joint speeds 14, last raw
  action 14, twist command 3, head command 4, body-pose command 6 = zeros on the robot), 14 actions in radians
  around home, action scale 1, 50 Hz. Joint order = runtime `POLICY_IDS` (10-14, 30-33, 20-24).
- **Home pose**: the runtime loads the walk policy with its own `DEFAULT_DEG` (knee -/+2 deg, ankle +/-20 deg), not
  the ONNX `default_joint_pos` (knee -/+0.29, ankle +/-22, also the shipped `xgoduck_walk.onnx`'s). The shipped policy
  runs with this offset too.
- **Smoothing not in training**: the runtime blends actions (`ACTION_ALPHA` 0.35 legs, 0.45 head), filters the gyro
  and joint speeds (EMA) and estimates gravity with a complementary filter.
- `sim2sim_eval.py` runs the ONNX file itself with these switched on one at a time (`RT_FILTER`, `RT_HOME`,
  `RT_SENSE`, `RT=1` for all; eval seed 1, 1,024 robots per terrain, hard ground). Under training conditions it
  reproduces `eval_rough.py` (onnxruntime check 8e-8). Warp's CPU backend does not reproduce the GPU physics (the
  training checkpoint falls there too), so run it on a GPU.

| Policy, runtime processing | Falls, hard ground | Walk | Turn |
|---|---|---|---|
| Best policy, training conditions | 1.9 | 77-83% | 65-68% |
| + action smoothing only / home pose only / sensor smoothing only | 3.2 / 2.5 / 2.0 | 73-83% | 64-66% |
| + all three | 3.3 | 73-77% | 64-66% |
| + all three, with its training pushes | 5.2 | 72-77% | 64-65% |
| Shipped `xgoduck_walk.onnx` (runtime 0.3.10), training conditions | 37.7 | 72-78% | 86-90% |
| Shipped, all three | 52.1 | 66-71% | 82-84% |
| Shipped, all three, with pushes | 58.6 | 66-71% | 82-84% |

  The best policy stays well inside the bars with the runtime's processing; action smoothing costs the most
  (about 1.3 falls). The shipped policy is a walking policy for flat ground: on flat ground both fall 0-1%, on hard
  stairs and bumps it falls about 18-26% each where the best policy falls about 1-2%. It follows turn commands
  better (82-90% against 64-68%).

### Stress tests

Same harness, runtime processing on, hard ground, eval seed 1 (totals of three terrains; flat ground separately).
Best policy (E88) and the two from-zero policies:

| Stress | Falls (E88 / from zero s42 / s7) | Walk | Turn |
|---|---|---|---|
| None | 4.4 / 3.2 / 2.9 | 67-77% | 64-74% |
| Battery fixed at 7.0 / 6.6 / 6.2 V (training 7.4-8.0 V, floor 7.0 V) | up to 10.4 / 8.0 / 9.1 at 6.2 V | 51-62% at 6.2 V | 51-64% |
| Foot friction 0.15 (training 0.2-0.8) | 16.5 / 12.2 / 12.6 | 44-61% | 59-77% |

Command delay: walking training already draws 5-30 ms every 5 ms step (`_apply_xgoduck_walk`; other tasks 0-30 ms in
`xgoduck_constants.py`), plus observation delays (gyro and gravity 0-20 ms, joint speeds 20 ms). A fixed total
command delay (`PERTURB_LAG`):

| Fixed command delay | 0 ms | 15 ms | 30 ms | 40 ms | 50 ms | 60 ms |
|---|---|---|---|---|---|---|
| Best policy, hard ground (flat) | 1.3 (0.1) | 2.1 (0.0) | 26.3 (0.6) | 77.5 (10.5) | 148 (41) | 247 (81) |
| Shipped `xgoduck_walk.onnx`, hard ground (flat) | 38.5 (0.1) | 50.6 (0.0) | 66.2 (1.0) | 103 (14) | 143 (40) | 230 (77) |

On flat ground both policies have the same delay margin (fine to 30 ms, failing from 40-50 ms). On hard ground the
best policy wants the total command delay below about 20 ms.

### Timing measured on real ducks

From LuwuDynamics/xgoduck_runtime_arduino (`docs/technical_reference.md`, `docs/ai-validation.md`; read-only
60 s captures with `tools/measure.py` on assembled robots, motors not enabled, so without walking load):

| Measurement | Value |
|---|---|
| STM32 servo / IMU feedback rate | 99.8-100 Hz |
| Policy (ONNX) rate on Linux | 49.8-50.1 Hz |
| Largest sensor-snapshot age seen by the policy | 9.7-10.9 ms |
| Largest age of the last command at the STM32 | about 10.1 ms (one capture: at most 20 ms) |

The STM32 runs its 100 Hz bus loop without waiting for Linux and publishes a state snapshot each cycle; the 50 Hz
policy thread reads the latest snapshot and skips a late cycle instead of queuing actions. Sensor age (up to about
11 ms), the policy's run time (not published for the walk ONNX) and the wait for the next STM32 cycle (up to about
10 ms) add up to roughly 10-30 ms from sensing to the new servo target. That lies inside the delays the policy is
trained with, with a modest margin on hard ground (the curve above). Walking load was not part of these captures.

Training with a wider command-delay range (5-45 ms, `XGODUCK_DELAY_MAX=9`, two seeds) halves the falls at 30-40 ms
(seed 42: 11.0 and 36.8 against 26.3 and 77.5) but costs slow turning (about 40% against 59-64%) and, on one seed,
walking (66-68% against 73-74%). Given the measured timing, the 5-30 ms default stays.

## What the policy asks of the servos

`servo_diag.py`, best policy, 512 robots, hard terrain with its training pushes (flat ground with normal pushes in
brackets). Torque in N·m (1 N·m = 10.2 kgf·cm), speed in rad/s, 99th percentile over robot-steps.

| Joints | Typical torque (p50) | Peak torque (p99) | Peak speed (p99) |
|---|---|---|---|
| Hip pitch, knee | 0.10-0.13 | 0.67-0.72 (0.47-0.55) | 9.4-10.3 |
| Ankle | 0.07 | 0.52-0.55 (0.49-0.50) | 7.8-8.3 |
| Hip roll, hip yaw | 0.04-0.06 | 0.28-0.34 (0.18-0.22) | 3.1-3.9 |
| Neck pitch, head pitch, head yaw | 0.05-0.07 | 0.37-0.56 (0.21-0.27) | 6.7-11.3 |
| Head roll | 0.03 | 0.19 (0.15) | 2.7 |

For comparison, the Feetech HD-1910 used by XgoDuck: 12 kgf·cm (1.18 N·m) stall and 0.109 s/60° (9.6 rad/s)
no-load at 6 V, 3.0 kgf·cm rated (supplier sheet in xgoduck_hardware docs/BOM.md). The simulated servo model
(`1910_m6.json`) limits torque to about 1.02 N·m, which the maximum reaches on most joints during impacts. The legs
use the servo close to its speed limit; the head joints move fast too (the policy swings the head to balance).

## Reproduce

```bash
# best setting, one seed (resumes the 5,000-iteration random-terrain base run)
EXTRA_TRAIN_ARGS="--agent.seed 7" IMAGE=xgoduck-rocm10:0.4 docker/rocm/exp.sh best-seed7 \
  XGODUCK_ROUGH_TERRAIN=curriculum-mixed \
  XGODUCK_ROUGH_PROPORTIONS=flat=0.05,pyramid_stairs=0.5,random_grid=0.4,pyramid_slope=0.05 \
  XGODUCK_SLOPE_TERRAIN=box XGODUCK_YAW_ONLY=1 XGODUCK_PUSH_SCALE=2.5 XGODUCK_PUSH_INTERVAL=1,3
# on the APU: CARD=0 PCI=<pci address> MEMKIND=gtt MEMLIMIT=<MiB> in front
```

Base run: `docker/rocm/train.sh Mjlab-Velocity-Rough-XgoDuck` with default (random) terrain, seed 42, stopped at
5,000 iterations; `exp.sh` uses `LOAD_RUN` / `LOAD_CKPT` to point at it, or `FROM_SCRATCH=1 ITERS=<n>`.

### Switches added for these experiments (all default off or default value)

| Variable | Effect |
|---|---|
| `XGODUCK_ROUGH_TERRAIN` | `curriculum`, `curriculum-mixed` (terrain rows, mixed types) |
| `XGODUCK_ROUGH_PROPORTIONS` | terrain-type shares, e.g. `flat=0.05,pyramid_stairs=0.5,random_grid=0.4,pyramid_slope=0.05` |
| `XGODUCK_SLOPE_TERRAIN=box` | slopes from solid blocks instead of a heightfield |
| `XGODUCK_PUSH_SCALE`, `XGODUCK_PUSH_INTERVAL` | push strength (x 0.3 m/s) and interval range in s (default `2,5`) |
| `XGODUCK_YAW_ONLY=1` | turn reward counts yaw only |
| `XGODUCK_TURN_WEIGHT`, `XGODUCK_LIN_WEIGHT` | tracking reward weights (default 3, 3) |
| `XGODUCK_LIN_STD` | speed tracking kernel std (default 0.22) |
| `XGODUCK_BODY_ANGVEL_WEIGHT` | roll/pitch-rate penalty weight (default -0.05) |
| `XGODUCK_FOOT_TARGET` | foot clearance target height |
| `XGODUCK_CRITIC_SCAN`, `XGODUCK_ACTOR_SCAN` | height scan for the critic / actor |
| `XGODUCK_PROMOTE_ERROR`, `XGODUCK_DIFFICULTY_RANGE` | terrain curriculum promotion and difficulty range |
| `XGODUCK_DELAY_MIN`, `XGODUCK_DELAY_MAX` | walking command-delay range in 5 ms physics steps (default 1, 6 = 5-30 ms) |
| `XGODUCK_INDEP_MIN_FRAC` | lowest single-axis practice command, share of the axis maximum (default 0.4) |
| `XGODUCK_PUSH_STILL_SCALE` | push scale for robots told to stand or turn on the spot (default off) |
| `XGODUCK_KP_RANGE`, `XGODUCK_ARMATURE_RANGE`, `XGODUCK_COM_RANGE` | servo gain, armature and centre-of-mass randomisation ranges |
| `XGODUCK_TURN_ONLY`, `XGODUCK_FOCUS` | focused practice: only turns on the spot, or any mix of command axes |
| `XGODUCK_TOF`, `XGODUCK_TOF_PITCH`, `XGODUCK_TOF_CLIP` | head ToF as 64 more inputs (default off) |
| `XGODUCK_PAD_MEAN`, `XGODUCK_PAD_STD` | normaliser start for padded inputs |

Evaluation: `EVAL_SEED`, `EVAL_PUSH=1`, `EVAL_NO_TURN=1`, `EVAL_REWARDS=1` (`eval_rough.py`).

## Open

- Done: the best setting trained from zero in one pipeline (random terrain then mixed, both with the new settings),
  two seeds: 2.65 falls, 3.05 with pushes, walking about 77%, turning about 74% / 78%, matching the warm-started best.
- Robustness: timing under walking load on a real duck; motor-strength variation beyond the battery-voltage range.
- Head ToF (`XGODUCK_TOF=1`, `tasks/tof.py`, checked with `tof_check.py`): mounted level as in the robot model it
  reaches the floor only 1.2-2 m ahead and gave no gain over blind (two seeds: 2.87 against 2.72 falls; stairs and
  slow turns worse on average). The real mounting angle is not documented; a downward tilt (`XGODUCK_TOF_PITCH`)
  would see closer ground. A ToF policy also needs a runtime change (0.3.10 feeds exactly 61 inputs).
- Cheaper servos: would need position feedback (the policy reads joint angles and speeds); a weaker head-servo model
  could be tested in simulation first.
