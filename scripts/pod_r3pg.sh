#!/usr/bin/env bash
# R3 (IEEE Access resubmission): retrain one block of the twelve configurations on the patient-grouped SIIM-ACR split
# (AMENDMENT_R3.md), then score the external sets once. One pod per stage pg_a ... pg_d.
# Env: GITHUB_TOKEN, KAGGLE_SECRET (kaggle.json content, "user:key", or a KGAT access token), STAGE, MAX_HOURS
# (hard stop), BRANCH (code, default r3-pg), OUT_BRANCH (results, default r/<stage>), GH_REPO.
export GIT_AUTHOR_NAME=ptx-runner GIT_COMMITTER_NAME=ptx-runner GIT_AUTHOR_EMAIL=ptx-runner@users.noreply.github.com GIT_COMMITTER_EMAIL=ptx-runner@users.noreply.github.com
set -uo pipefail
export GIT_TERMINAL_PROMPT=0 PYTHONPATH=.
GH_REPO=${GH_REPO:-yazanjer/paper-ptx-deconfound-tbd-ahmadhar}; export GH_REPO
STAGE=${STAGE:?set STAGE}; BRANCH=${BRANCH:-r3-pg}; OUT_BRANCH=${OUT_BRANCH:-r/$STAGE}; MAX_HOURS=${MAX_HOURS:-12}
WS=/workspace; RAW=$WS/raw; DATA=$WS/data; R=$WS/r3code; LOG=$WS/r3.log
mkdir -p $RAW $DATA
exec > >(tee -a $LOG) 2>&1
echo "=== r3 $STAGE start $(date -u) pod=${RUNPOD_POD_ID:-local} max=${MAX_HOURS}h"
( sleep $(python -c "print(int(float('$MAX_HOURS')*3600))"); echo "=== hard stop"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
push() {  # results go to their own branch per pod; the code branch is never touched
  [ -d $R/.git ] || return 0
  ( cd $R && mkdir -p results/r3 && cp $LOG results/r3/pod_log_$STAGE.txt && git add -f results/r3; git add results/runs 2>/dev/null; \
    { git diff --cached --quiet || git commit -qm "r3 $STAGE: $1"; } && git push -qf origin HEAD:refs/heads/$OUT_BRANCH && echo "pushed: $1" ) || echo "push failed (continuing)"
}
stopnow() { echo "=== stop: $1 $(date -u)"; echo "$1" > $R/results/r3/STATUS_$STAGE 2>/dev/null; push "final: $1"; sleep 60; runpodctl stop pod "$RUNPOD_POD_ID"; sleep infinity; }
unz() { python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$1" "$2"; }
fetch_zip() { for i in $(seq 1 ${3:-12}); do code=$(curl -sL -w "%{http_code}" -o "$2" "$1"); python -c "import zipfile,sys; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)" "$2" && return 0; echo "retry $i $1 (HTTP $code, $(head -c 200 "$2" | tr -d "\n" | tr -cd "[:print:]"))"; sleep $((120 + RANDOM % 180)); done; return 1; }

# ---- code
if [ ! -d $R/.git ]; then
  git clone -q -b $BRANCH "https://x-access-token:${GITHUB_TOKEN}@github.com/${GH_REPO}.git" $R || { echo "FATAL clone"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; sleep infinity; }
fi
cd $R && git checkout -q -B r3-pod-$STAGE && mkdir -p results/r3
# the amendment must be the frozen one
[ "$(sha256sum AMENDMENT_R3.md | cut -d' ' -f1)" = "$(cat results/amendment_r3_hash.txt)" ] || stopnow "amendment hash mismatch"
push "start"
pip install -q -r requirements.txt 2>&1 | tail -2
python -c "import torch;print('torch',torch.__version__,torch.cuda.get_device_name(0))" || stopnow "no gpu"

# ---- kaggle credentials (never printed)
mkdir -p ~/.kaggle
python - <<'PY' || stopnow "kaggle secret format not recognised"
import json, os, sys
s = os.environ.get("KAGGLE_SECRET", "").strip()
p = os.path.expanduser("~/.kaggle/kaggle.json")
if s.startswith("{"):
    d = json.loads(s); json.dump({"username": d["username"], "key": d["key"]}, open(p, "w"))
elif ":" in s:
    u, k = s.split(":", 1); json.dump({"username": u, "key": k}, open(p, "w"))
elif s.startswith("KGAT"):
    open(os.path.expanduser("~/.kaggle/access_token"), "w").write(s)
else:
    sys.exit(1)
os.chmod(p, 0o600) if os.path.exists(p) else None
print("kaggle credentials written")
PY
[ -f ~/.kaggle/access_token ] && export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"

prep_external() {  # external sets are needed only after training; Zenodo can be briefly unavailable
  if [ ! -f $DATA/ptx498/manifest.csv ]; then
    fetch_zip "https://zenodo.org/api/records/8266529/files/PTX-498-v2-fix.zip/content" $RAW/ptx498.zip && unz $RAW/ptx498.zip $RAW/ptx498 \
      && python -m ptx.data.prepare ptx498 --raw $RAW/ptx498 --out $DATA && rm -rf $RAW/ptx498 $RAW/ptx498.zip || return 1
  fi
  if [ ! -f $DATA/nih/manifest.csv ]; then
    fetch_zip "https://zenodo.org/api/records/22839698/files/Pneumothorax_Zenodo_READY_v1.0.0.zip/content" $RAW/nih_cohort.zip && unz $RAW/nih_cohort.zip $RAW/nih_cohort || return 1
    python scripts/r1_fetch_nih.py --raw $RAW/nih --splits splits_pg --split test || return 1
    python -m ptx.data.prepare nih --raw $RAW/nih --cohort $RAW/nih_cohort --out $DATA || return 1
  fi
}

# ---- data (SIIM only before training)
if [ ! -f $DATA/siim/manifest.csv ]; then
  [ -n "$(find $RAW/siim -name '*.dcm' 2>/dev/null | head -1)" ] || kaggle datasets download -d jesperdramsch/siim-acr-pneumothorax-segmentation-data -p $RAW/siim --unzip -q || stopnow "siim download"
  python -m ptx.data.prepare siim --raw $RAW/siim --out $DATA && rm -rf $RAW/siim || stopnow "siim prepare"
fi
python -m ptx.data.device_labels --data $DATA --splits splits_pg --target siim --sync || stopnow "device labels"
push "data ready"

# ---- train (internal sets only), then external once
( while true; do sleep 1200; push "progress $(date -u +%H:%M)"; done ) &
NAMES=$(python -c "import yaml;E=yaml.safe_load(open('configs/experiments.yaml'));print(' '.join(i['config'] for i in E['stages']['$STAGE']))")
BUDGET=$(python -c "print(round(float('$MAX_HOURS')-1.0,2))")
python scripts/run_queue.py --stage $STAGE --data $DATA --hours $BUDGET || echo "WARN queue exit $?"
python scripts/upload_weights.py --runs results/runs --only $NAMES --tag weights-r3pg || echo "WARN weight upload"
push "training finished"
if prep_external; then
  python -m ptx.evaluate_external --runs results/runs --only $NAMES || echo "WARN external exit $?"
else echo "WARN external data unavailable; weights are on release weights-r3pg for a later evaluation pod"; fi
n=$(ls -d results/runs/pg_*/seed*/EXTERNAL_DONE 2>/dev/null | wc -l)
stopnow "complete ($n runs with external predictions)"
