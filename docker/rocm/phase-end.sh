#!/usr/bin/env bash
# Wait for the training run started after <stamp> to end (stops it on a Traceback in its log or card memory above
# MEMLIMIT MiB), then eval_rough.py hard and easy (EVAL_ENVS robots per terrain) and a video of its final checkpoint.
# Settings: CARD (HIP device, 1), PCI + MEMKIND (vram, or gtt on an APU), IMAGE (xgoduck-rocm10:0.2), MEMLIMIT (31500).
#   docker/rocm/phase-end.sh <launch stamp file> <label>      (exp.sh calls it)
set -u
S=$1; LABEL=$2
until D=$(find ~/xgoduck_rl/logs/rsl_rl/xgoduck_velocity -maxdepth 1 -mindepth 1 -type d -newer $S | head -1) && [ -n "$D" ]; do sleep 10; done
until L=$(find ~/xgoduck_rl/logs/console -name '*Velocity-Rough*' -newer $S | head -1) && [ -n "$L" ]; do sleep 5; done
until C=$(docker ps --format '{{.Names}}' | grep '^xgoduck-train-' | head -1) && [ -n "$C" ]; do sleep 5; done
IMG=${IMAGE:-xgoduck-rocm10:0.2}; RUN="docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 -e HIP_VISIBLE_DEVICES=${CARD:-1} -e HIPRTC_COMPILE_OPTIONS_APPEND=-mwavefrontsize64 -e MJW_LAUNCH_CACHE=0 ${XGODUCK_SLOPE_TERRAIN:+-e XGODUCK_SLOPE_TERRAIN=$XGODUCK_SLOPE_TERRAIN} -v $HOME/xgoduck_rl:/work -v $HOME/.cache/xgoduck/kc-${IMG//[:\/]/-}-w64:/root/.cache/warp $IMG"
dv=/sys/bus/pci/devices/${PCI:-0000:0b:00.0}; peak=0; mk=${MEMKIND:-vram}
while docker ps --format '{{.Names}}' | grep -q "^$C$"; do
  m=$(( $(cat $dv/mem_info_${mk}_used)/1048576 )); [ $m -gt $peak ] && peak=$m
  grep -q Traceback $L && { echo "$(date +%H:%M) ERROR in log"; docker stop -t 20 $C >/dev/null; break; }
  [ $m -gt ${MEMLIMIT:-31500} ] && { echo "$(date +%H:%M) card memory $m MiB"; docker stop -t 20 $C >/dev/null; break; }
  sleep 60
done
echo "$LABEL: $(date +%H:%M) run ended; folder $D; card 2 peak $peak MiB"
grep -E "Learning iteration|Mean reward|Mean episode length|terrain_levels/mean" $L | tail -4
F=$(ls $D | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1); R=/work/logs/rsl_rl/xgoduck_velocity/$(basename $D)
echo "final checkpoint $F"
for band in hard easy; do $RUN python docker/rocm/eval_rough.py $R/$F ${EVAL_ENVS:-512} $band 2>&1 | grep -E "difficulty|Error|Traceback"; done
$RUN bash -c "python docker/rocm/play_video.py Mjlab-Velocity-Rough-XgoDuck $R/$F 500 4 >/dev/null 2>&1 && mv $R/videos/play/rl-video-step-0.mp4 $R/videos/play/${F%.pt}.mp4 && chmod -R a+rwx $R/videos && echo video $D/videos/play/${F%.pt}.mp4"
echo "$LABEL done $(date +%H:%M)"
