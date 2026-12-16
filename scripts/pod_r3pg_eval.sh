#!/usr/bin/env bash
# R3: score the external sets once for the 54 pg_ runs (AMENDMENT_R3.md). Weights from release weights-r3pg,
# per-run outputs from branches r/pg_a..r/pg_d. External archives come from mirrors of the Zenodo files
# (PTX_URL, NIH_COHORT_URL) because Zenodo refused downloads from the training pods (HTTP 403).
# Env: GITHUB_TOKEN, KAGGLE_SECRET, PTX_URL, NIH_COHORT_URL, MAX_HOURS, GH_REPO.
export GIT_AUTHOR_NAME=ptx-runner GIT_COMMITTER_NAME=ptx-runner GIT_AUTHOR_EMAIL=ptx-runner@users.noreply.github.com GIT_COMMITTER_EMAIL=ptx-runner@users.noreply.github.com
set -uo pipefail
export GIT_TERMINAL_PROMPT=0 PYTHONPATH=.
GH_REPO=${GH_REPO:-yazanjer/paper-ptx-deconfound-tbd-ahmadhar}; export GH_REPO
MAX_HOURS=${MAX_HOURS:-2}; OUT_BRANCH=r/pg_eval
Z=https://zenodo.org
PTX_URL=${PTX_URL:-$Z/api/records/8266529/files/PTX-498-v2-fix.zip/content,$Z/records/8266529/files/PTX-498-v2-fix.zip?download=1}
NIH_COHORT_URL=${NIH_COHORT_URL:-$Z/api/records/22839698/files/Pneumothorax_Zenodo_READY_v1.0.0.zip/content,$Z/records/22839698/files/Pneumothorax_Zenodo_READY_v1.0.0.zip?download=1}
WS=/workspace; RAW=$WS/raw; DATA=$WS/data; R=$WS/r3code; LOG=$WS/r3eval.log
mkdir -p $RAW $DATA; exec > >(tee -a $LOG) 2>&1
echo "=== r3 eval start $(date -u) pod=${RUNPOD_POD_ID:-local} max=${MAX_HOURS}h"
( sleep $(python -c "print(int(float('$MAX_HOURS')*3600))"); echo "=== hard stop"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
push() { ( cd $R && mkdir -p results/r3 && cp $LOG results/r3/pod_log_eval.txt && git add -f results/r3; git add results/runs_pg 2>/dev/null; \
  { git diff --cached --quiet || git commit -qm "r3 eval: $1"; } && git push -qf origin HEAD:refs/heads/$OUT_BRANCH && echo "pushed: $1" ) || echo "push failed"; }
stopnow() { echo "=== stop: $1 $(date -u)"; echo "$1" > $R/results/r3/STATUS_eval; push "final: $1"; sleep 60; runpodctl stop pod "$RUNPOD_POD_ID"; sleep infinity; }
get() {  # python-requests download; tries each URL in turn (Zenodo answered curl from the training pods with 403)
  python - "$2" $1 <<'PY'
import sys, time, zipfile, requests
out, urls = sys.argv[1], sys.argv[2].split(",")
for attempt in range(4):
    for u in urls:
        try:
            with requests.get(u, stream=True, timeout=120, headers={"User-Agent": "python-requests/2.32"}) as r:
                print("GET", u, r.status_code, flush=True)
                if r.status_code != 200:
                    continue
                with open(out, "wb") as f:
                    for c in r.iter_content(1 << 22):
                        f.write(c)
            if zipfile.is_zipfile(out):
                sys.exit(0)
        except Exception as e:
            print("error", u, repr(e)[:200], flush=True)
    time.sleep(60)
sys.exit(1)
PY
}
unz() { python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$1" "$2"; }
cd $R && git checkout -q -B r3-eval && mkdir -p results/r3 results/runs_pg
[ "$(sha256sum AMENDMENT_R3.md | cut -d' ' -f1)" = "$(cat results/amendment_r3_hash.txt)" ] || stopnow "amendment hash mismatch"
for s in pg_a pg_b pg_c pg_d; do
  git fetch -q --depth=1 origin r/$s && git archive FETCH_HEAD results/runs | tar -x -C /tmp && cp -rn /tmp/results/runs/pg_* results/runs_pg/ ; rm -rf /tmp/results
done
echo "pg runs with DONE: $(ls results/runs_pg/*/seed*/DONE | wc -l)"
pip install -q -r requirements.txt 2>&1 | tail -1
python scripts/fetch_weights.py --runs results/runs_pg --tag weights-r3pg || stopnow "weights"
mkdir -p ~/.kaggle
python - <<'PY' || stopnow "kaggle secret"
import json, os, sys
s = os.environ.get("KAGGLE_SECRET", "").strip(); p = os.path.expanduser("~/.kaggle/kaggle.json")
if s.startswith("{"):
    d = json.loads(s); json.dump({"username": d["username"], "key": d["key"]}, open(p, "w"))
elif ":" in s:
    u, k = s.split(":", 1); json.dump({"username": u, "key": k}, open(p, "w"))
elif s.startswith("KGAT"):
    open(os.path.expanduser("~/.kaggle/access_token"), "w").write(s)
else:
    sys.exit(1)
os.path.exists(p) and os.chmod(p, 0o600)
PY
[ -f ~/.kaggle/access_token ] && export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
get "$PTX_URL" $RAW/ptx498.zip && unz $RAW/ptx498.zip $RAW/ptx498 && python -m ptx.data.prepare ptx498 --raw $RAW/ptx498 --out $DATA || stopnow "ptx498"
get "$NIH_COHORT_URL" $RAW/nih_cohort.zip && unz $RAW/nih_cohort.zip $RAW/nih_cohort || stopnow "nih cohort"
python scripts/r3_fetch_nih_box.py --raw $RAW/nih --splits splits_pg --split test || echo "box fetch failed"
python scripts/r1_fetch_nih.py --raw $RAW/nih --splits splits_pg --split test || stopnow "nih fetch"
python -m ptx.data.prepare nih --raw $RAW/nih --cohort $RAW/nih_cohort --out $DATA || stopnow "nih prepare"
python - <<PY
import glob, yaml
for p in glob.glob("results/runs_pg/*/seed*/config.yaml"):
    c = yaml.safe_load(open(p)); c["data"]["root"] = "$DATA"; yaml.safe_dump(c, open(p, "w"))
PY
push "data ready"
python -m ptx.evaluate_external --runs results/runs_pg || echo "WARN external exit $?"
n=$(ls results/runs_pg/*/seed*/EXTERNAL_DONE 2>/dev/null | wc -l)
stopnow "complete ($n runs with external predictions)"
