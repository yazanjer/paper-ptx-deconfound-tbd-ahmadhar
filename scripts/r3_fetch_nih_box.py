"""Fetch the NIH ChestX-ray14 PNGs of one nih.csv split from the official NIH Box archives (images_001..012.tar.gz).

Used when the Kaggle API rate-limits per-file downloads (HTTP 429). Streams each archive and keeps only the needed files.
    python scripts/r3_fetch_nih_box.py --raw /workspace/raw/nih --splits splits_pg --split test
"""
import argparse
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

BOX = "https://nihcc.box.com/shared/static/{}.gz"
LINKS = ["vfk49d74nhbxq3nqjg0900w5nvkorp5c", "i28rlmbvmfjbl8p2n3ril0pptcmcu9d1", "f1t00wrtdk94satdfb9olcolqx20z2jp",
         "0aowwzs5lhjrceb3qp67ahp0rd1l1etg", "v5e3goj22zr6h8tzualxfsqlqaygfbsn", "asi7ikud9jwnkrnkj99jnpfkjdes7l6l",
         "jn1b4mw4n6lnh74ovmcjb8y48h8xj07n", "tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j", "upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj",
         "l6nilvfa9cg3s28tqv1qc1olm3gnz54p", "hhq8fkdgvcari67vfhs7ppg2w6ni4jze", "ioqwiy20ihqwyr8pf4c24eazhh281pbu"]
UPPER = ["00001335_006", "00003923_013", "00006585_006", "00009232_003", "00011558_007", "00013774_025",
         "00016051_009", "00018387_034", "00020945_049", "00024717_000", "00028173_002", "99999999_999"]

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--splits", type=Path, default=Path("splits"))
ap.add_argument("--split", default="test")
a = ap.parse_args()
a.raw.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(a.splits / "nih.csv").query("split == @a.split").image_id.tolist()


def missing():
    return {f"{i}.png" for i in ids if not (a.raw / f"{i}.png").exists()}


def pull(k: int) -> int:
    try:
        return _pull(k)
    except Exception as e:
        print(f"box images_{k + 1:03d}: error {e!r}"[:300], flush=True)
        return 0


def _pull(k: int) -> int:
    want, n = missing(), 0
    with requests.get(BOX.format(LINKS[k]), stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = False
        with tarfile.open(fileobj=r.raw, mode="r|gz") as t:
            for m in t:
                name = Path(m.name).name
                if m.isfile() and name in want:
                    data = t.extractfile(m).read()
                    tmp = a.raw / (name + ".part")
                    tmp.write_bytes(data)
                    tmp.replace(a.raw / name)
                    n += 1
    print(f"box images_{k + 1:03d}: {n} files", flush=True)
    return n


need = sorted({next(i for i, u in enumerate(UPPER) if f[:-4] <= u) for f in missing()})
print(f"nih box: {len(missing())} missing; archives {[k + 1 for k in need]}", flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(pull, need))
left = missing()
if left:  # folder boundaries are approximate: scan the remaining archives
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(pull, [k for k in range(12) if k not in need]))
print(f"nih box done: {len(ids) - len(missing())}/{len(ids)}", flush=True)
