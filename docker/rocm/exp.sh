#!/usr/bin/env bash
# One Velocity-Rough experiment: resume a checkpoint (LOAD_RUN / LOAD_CKPT, default the 5,000-iteration random-terrain
# run) for ITERS iterations (1,500) with the given settings, then eval_rough.py on hard and easy terrain (EVAL_ENVS
# robots per terrain, 1,024) and a video of the run's final checkpoint (phase-end.sh). Runs in the foreground.
#   docker/rocm/exp.sh <label> [VAR=value ...]
#   e.g. docker/rocm/exp.sh mixed-slope50 XGODUCK_ROUGH_TERRAIN=curriculum-mixed \
#          XGODUCK_ROUGH_PROPORTIONS=flat=0.05,pyramid_stairs=0.2,random_grid=0.25,pyramid_slope=0.5
# Extra train flags: EXTRA_TRAIN_ARGS="--agent.seed 7" (the run seed; --env.seed is not it: E8 ran with 42).
# On marvin (APU): CARD=0 PCI=0000:c5:00.0 MEMKIND=gtt MEMLIMIT=110000 IMAGE=xgoduck-rocm10:0.3 docker/rocm/exp.sh ...
# Training mode first on that host (`lab training-mode on --only zaphod|marvin`).
set -u
LABEL=$1; shift
mkdir -p ~/.cache/xgoduck; S=~/.cache/xgoduck/exp-$LABEL.stamp; touch $S
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# This run's own identity, so phase-end.sh never follows another run's container, log or folder.
export CONTAINER_NAME="xgoduck-train-${LABEL//[^A-Za-z0-9_.-]/-}-$(date +%m%d%H%M%S)"
export CONSOLE="$REPO/logs/console/$(date +%Y-%m-%d_%H%M%S)-exp-$LABEL.log"
export EXP_SETTINGS="$*"
# FROM_SCRATCH=1: no resume; ITERS is then the whole run (e.g. ITERS=6500).
if [ "${FROM_SCRATCH:-0}" = 1 ]; then RESUME_ARGS=""; export EXP_RESUME=""
else RESUME_ARGS="--agent.resume True --agent.load-run ${LOAD_RUN:-2026-12-16_15-54-57_xgoduck} --agent.load-checkpoint ${LOAD_CKPT:-model_5000.pt}"
  export EXP_RESUME="logs/rsl_rl/xgoduck_velocity/${LOAD_RUN:-2026-12-16_15-54-57_xgoduck}/${LOAD_CKPT:-model_5000.pt}"; fi
export EXP_ITERS=${ITERS:-1500} EXP_EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
echo "$LABEL: $(date '+%F %H:%M') start; settings: $*; container $CONTAINER_NAME"
( cd "$REPO" && env "$@" NJMAX=512 setsid nohup docker/rocm/train.sh Mjlab-Velocity-Rough-XgoDuck $RESUME_ARGS \
    --agent.max-iterations ${ITERS:-1500} ${EXTRA_TRAIN_ARGS:-} \
    > ~/.cache/xgoduck/exp-$LABEL.launch 2>&1 < /dev/null & )
env "$@" EVAL_ENVS=${EVAL_ENVS:-1024} "$(dirname "$0")/phase-end.sh" $S $LABEL  # settings reach the eval too (slope terrain)
