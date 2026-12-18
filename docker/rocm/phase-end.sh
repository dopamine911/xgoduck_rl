#!/usr/bin/env bash
# Follow one training run to its end, then eval_rough.py hard and easy (EVAL_ENVS robots per terrain), a video of its
# final checkpoint and manifest.json (settings, image, git state, seed, checkpoint hashes, results) in the run folder.
#   docker/rocm/phase-end.sh <launch stamp file> <label>      (exp.sh calls it)
# The run: CONTAINER_NAME and CONSOLE from exp.sh (exact); without them, the first training container / Velocity-Rough log
# newer than the stamp (old behaviour, unsafe with two runs on one host). The run folder is read from that log.
# Stops the run on a Traceback in its log or card memory above MEMLIMIT MiB. Ends with "<label> done" (exit 0) or
# "<label> FAILED: <reason>" (exit 1), also when training never starts (STARTUP_TIMEOUT s, default 1800).
# Settings: CARD (HIP device, 1), PCI + MEMKIND (vram, or gtt on an APU), IMAGE (xgoduck-rocm10:0.2), MEMLIMIT (31500).
set -u
S=$1; LABEL=$2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T0=$(date +%s); START=$(date -Iseconds); TIMEOUT=${STARTUP_TIMEOUT:-1800}
IMG=${IMAGE:-xgoduck-rocm10:0.2}; PEAK=0; STOP=""; STATUS=ok; REASON=""; D=""; F=""
MDIR=~/.cache/xgoduck/manifests; mkdir -p "$MDIR"; EVALS=$(mktemp)
fail() { STATUS=failed; REASON=$1; echo "$LABEL FAILED: $1 ($(date +%H:%M))"; }
waited() { [ $(( $(date +%s) - T0 )) -gt $1 ]; }
running() { docker ps --format '{{.Names}}' | grep -qx "$1"; }

manifest() {  # writes $MDIR/<label>.json and copies it into the run folder (root-owned: through a container)
  M_LABEL=$LABEL M_STATUS=$STATUS M_REASON=$REASON M_REPO=$REPO M_D=$D M_F=$F M_IMG=$IMG M_C=${C:-} M_L=${L:-} \
  M_START=$START M_STOP=$STOP M_PEAK=$PEAK M_VIDEO=${VIDEO:-} python3 - "$MDIR/$LABEL.json" "$EVALS" <<'PY'
import json, os, re, subprocess, sys, hashlib, socket
out, evals = sys.argv[1], sys.argv[2]
def sh(*a):
    try: return subprocess.run(a, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception: return ""
def sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except Exception: return None
E = os.environ
repo, d, f = E["M_REPO"], E["M_D"], E["M_F"]
seed = None
try: seed = int(re.search(r"^seed:\s*(\d+)", open(os.path.join(d, "params", "agent.yaml")).read(), re.M).group(1))
except Exception: pass
res = {}
for line in open(evals):
    m = re.match(r"(\S+)\s+difficulty \(([\d.]+), ([\d.]+)\): fell\s+([\d.]+)% of (\d+), linear velocity error ([\d.]+) m/s, yaw-rate error ([\d.]+)", line)
    if m:
        band = "hard" if m.group(2) == "0.7" else "easy" if m.group(2) == "0.0" else f"{m.group(2)}-{m.group(3)}"
        res.setdefault(band, {})[m.group(1)] = {"fell_pct": float(m.group(4)), "robots": int(m.group(5)),
                                               "lin_err": float(m.group(6)), "yaw_err": float(m.group(7))}
resume = os.environ.get("EXP_RESUME", "")
m = {
  "label": E["M_LABEL"], "status": E["M_STATUS"], "reason": E["M_REASON"], "host": socket.gethostname(),
  "settings": os.environ.get("EXP_SETTINGS", ""), "extra_train_args": os.environ.get("EXP_EXTRA_TRAIN_ARGS", ""),
  "iterations": os.environ.get("EXP_ITERS"), "seed": seed,
  "image": E["M_IMG"], "image_id": sh("docker", "image", "inspect", "--format", "{{.Id}}", E["M_IMG"]),
  "git_commit": sh("git", "-C", repo, "rev-parse", "HEAD"),
  "git_dirty_tracked_files": len([l for l in sh("git", "-C", repo, "status", "--porcelain", "-uno").splitlines() if l]),
  "container": E["M_C"], "console": E["M_L"], "run_folder": d,
  "start": E["M_START"], "end": sh("date", "-Iseconds"), "stopped_by": E["M_STOP"], "card_peak_mib": int(E["M_PEAK"]),
  "resume_checkpoint": resume, "resume_sha256": sha(os.path.join(repo, resume)) if resume else None,
  "final_checkpoint": f, "final_sha256": sha(os.path.join(d, f)) if f else None,
  "eval": res, "hard_total_stairs_grid_slope": round(sum(res.get("hard", {}).get(k, {}).get("fell_pct", 0)
               for k in ("pyramid_stairs", "random_grid", "pyramid_slope")), 2) if res.get("hard") else None,
  "eval_env": {"XGODUCK_SLOPE_TERRAIN": os.environ.get("XGODUCK_SLOPE_TERRAIN", "hfield")},
  "video": E["M_VIDEO"] or None,
}
json.dump(m, open(out, "w"), indent=2)
PY
  [ -n "$D" ] && [ -d "$D" ] && docker run --rm -v "$D:/d" -v "$MDIR:/m:ro" "$IMG" cp "/m/$LABEL.json" /d/manifest.json
  echo "manifest $MDIR/$LABEL.json${D:+ (and $D/manifest.json)}"
}
finish() { VIDEO=${VIDEO:-}; manifest; rm -f "$EVALS"
  if [ "$STATUS" = ok ]; then echo "$LABEL done $(date +%H:%M)"; exit 0; else echo "$LABEL FAILED $(date +%H:%M)"; exit 1; fi; }

# 1. the container and its console log
if [ -n "${CONTAINER_NAME:-}" ]; then
  C=$CONTAINER_NAME; L=${CONSOLE:?CONSOLE must come with CONTAINER_NAME}
  until running "$C" || [ -s "$L" ]; do waited 300 && { fail "container $C never started (launch log: ~/.cache/xgoduck/exp-$LABEL.launch)"; tail -5 ~/.cache/xgoduck/exp-$LABEL.launch 2>/dev/null; finish; }; sleep 5; done
else
  until L=$(find "$REPO/logs/console" -name '*Velocity-Rough*' -newer "$S" | head -1) && [ -n "$L" ]; do waited 300 && { fail "no console log"; finish; }; sleep 5; done
  until C=$(docker ps --format '{{.Names}}' | grep '^xgoduck-train-' | head -1) && [ -n "$C" ]; do waited 300 && { fail "no training container"; finish; }; sleep 5; done
fi
# 2. the run folder, as this run's log names it
until D=$(sed 's/\x1b\[[0-9;]*m//g' "$L" 2>/dev/null | grep -oE 'Logging experiment in directory: \S+' | head -1 | awk '{print $NF}') && [ -n "$D" ]; do
  running "$C" || { fail "training ended before it created its run folder"; tail -5 "$L"; finish; }
  waited "$TIMEOUT" && { fail "no run folder after ${TIMEOUT}s"; docker stop -t 20 "$C" >/dev/null; finish; }
  sleep 10
done
D="$REPO/$D"
RUN="docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 -e HIP_VISIBLE_DEVICES=${CARD:-1} -e HIPRTC_COMPILE_OPTIONS_APPEND=-mwavefrontsize64 -e MJW_LAUNCH_CACHE=0 ${XGODUCK_SLOPE_TERRAIN:+-e XGODUCK_SLOPE_TERRAIN=$XGODUCK_SLOPE_TERRAIN} -v $REPO:/work -v $HOME/.cache/xgoduck/kc-${IMG//[:\/]/-}-w64:/root/.cache/warp $IMG"
dv=/sys/bus/pci/devices/${PCI:-0000:0b:00.0}; mk=${MEMKIND:-vram}
# 3. watch it
while running "$C"; do
  m=$(( $(cat $dv/mem_info_${mk}_used)/1048576 )); [ $m -gt $PEAK ] && PEAK=$m
  grep -q Traceback "$L" && { STOP="traceback in log"; echo "$(date +%H:%M) ERROR in log"; docker stop -t 20 "$C" >/dev/null; break; }
  [ $m -gt ${MEMLIMIT:-31500} ] && { STOP="card memory $m MiB"; echo "$(date +%H:%M) card memory $m MiB"; docker stop -t 20 "$C" >/dev/null; break; }
  sleep 60
done
grep -qE "Traceback|Memory access fault|hipError" "$L" && [ -z "$STOP" ] && STOP="error in log after exit"
echo "$LABEL: $(date +%H:%M) run ended; folder $D; card peak $PEAK MiB${STOP:+; stopped: $STOP}"
grep -E "Learning iteration|Mean reward|Mean episode length|terrain_levels/mean" "$L" | tail -4
F=$(ls "$D" 2>/dev/null | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)
[ -z "$F" ] && { fail "no checkpoint in $D"; finish; }
[ -n "$STOP" ] && fail "run stopped: $STOP (evaluating its last checkpoint $F anyway)"
R=/work/${D#$REPO/}
echo "final checkpoint $F"
# 4. evaluate, video
for band in hard easy; do $RUN python docker/rocm/eval_rough.py $R/$F ${EVAL_ENVS:-512} $band 2>&1 | grep -E "difficulty|Error|Traceback" | tee -a "$EVALS"; done
grep -qE "Error|Traceback" "$EVALS" && fail "evaluation error"
[ $(grep -c "difficulty" "$EVALS") -ge 8 ] || fail "evaluation incomplete ($(grep -c difficulty "$EVALS") of 8 terrain lines)"
VIDEO=""
$RUN bash -c "python docker/rocm/play_video.py Mjlab-Velocity-Rough-XgoDuck $R/$F 500 4 >/dev/null 2>&1 && mv $R/videos/play/rl-video-step-0.mp4 $R/videos/play/${F%.pt}.mp4 && chmod -R a+rwx $R/videos" && VIDEO="$D/videos/play/${F%.pt}.mp4" && echo "video $VIDEO" || echo "video failed"
finish
