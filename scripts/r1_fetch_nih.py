"""Download only the NIH ChestX-ray14 PNGs of the device-cohort test split (and Data_Entry_2017.csv) from Kaggle.

    python scripts/r1_fetch_nih.py --raw /workspace/raw/nih --splits splits
"""
import argparse
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

DS = "nih-chest-xrays/data"
# last image of each archive folder in NIH ChestX-ray14 (images_001 ... images_012)
UPPER = ["00001335_006", "00003923_013", "00006585_006", "00009232_003", "00011558_007", "00013774_025",
         "00016051_009", "00018387_034", "00020945_049", "00024717_000", "00028173_002", "99999999_999"]

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--splits", type=Path, default=Path("splits"))
ap.add_argument("--split", default="test")
a = ap.parse_args()
a.raw.mkdir(parents=True, exist_ok=True)
api = KaggleApi()
api.authenticate()


def get(path: str, dest: Path) -> bool:
    for attempt in range(4):
        try:
            api.dataset_download_file(DS, path, path=str(dest), quiet=True)
            break
        except BaseException as e:  # kaggle may raise SystemExit on HTTP errors (e.g. 429)
            msg = str(e)
            if "404" in msg or "not found" in msg.lower():
                return False
            time.sleep(5 * (attempt + 1))
    else:
        return False
    name = Path(path).name
    return settle(name, dest)


def settle(name: str, dest: Path) -> bool:
    """Newer kaggle clients keep the archive path (dest/images_00k/images/x.png) and may zip it; move it to dest/x.png."""
    if (dest / name).exists():
        return True
    for z in list(dest.rglob(name + ".zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
        z.unlink()
    for f in dest.rglob(name):
        if f.is_file():
            f.replace(dest / name)
            return True
    return False


ids = pd.read_csv(a.splits / "nih.csv").query("split == @a.split").image_id.tolist()


def one(iid):
    if settle(f"{iid}.png", a.raw):
        return iid, True
    first = next(i for i, u in enumerate(UPPER) if iid <= u)
    order = [first] + [i for i in (first + 1, first - 1) if 0 <= i < 12] + [i for i in range(12) if abs(i - first) > 1]
    for k in order:
        if get(f"images_{k + 1:03d}/images/{iid}.png", a.raw):
            return iid, True
    return iid, False


meta = a.raw.parent / "Data_Entry_2017.csv"
if not meta.exists():
    get("Data_Entry_2017.csv", a.raw.parent)
print("metadata:", meta.exists(), flush=True)
res = []
with ThreadPoolExecutor(int(os.environ.get("NIH_THREADS", "6"))) as ex:
    for k, r in enumerate(ex.map(one, ids)):
        res.append(r)
        if k % 50 == 0:
            print(f"nih fetch {k}/{len(ids)} ok={sum(r[1] for r in res)}", flush=True)
miss = [i for i, ok in res if not ok]
print(f"nih {a.split}: {len(ids) - len(miss)}/{len(ids)} images; missing {miss[:10]}")
