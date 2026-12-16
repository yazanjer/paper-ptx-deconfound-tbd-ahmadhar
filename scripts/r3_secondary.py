"""R3: PTX-498 sensitivity and SIIM internal-test AUROC for the original (pb_) and patient-grouped (pg_) runs.

Seed-averaged scores at the validation threshold, as in the paper. Writes results/r3/secondary.json.
    PYTHONPATH=. python scripts/r3_secondary.py
"""
import json
from pathlib import Path

import numpy as np

from ptx.eval.acceptance import load_run

NAMES = ["full", "no_c2", "no_c4", "base", "sens_lambda001", "sens_lambda1", "bl_unet_r34_kaggle", "bl_segformer_b2",
         "bl_groupdro", "bl_bandaru_auxcls", "bl_raddino_probe", "bl_raddino_ft"]


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


out = {}
for tag, root in [("pb", Path("results/runs")), ("pg", Path("results/runs_pg"))]:
    for n in NAMES:
        r = f"{tag}_{n}"
        p = load_run(root, r, "siim", "ptx498", "test")
        k = int((p["df"].score >= p["thr"]).sum()); m = len(p["df"])
        i = load_run(root, r, "siim", "siim", "test_internal")["df"]
        out[r] = {"ptx498_sens": round(k / m, 4), "ptx498_k": k, "ptx498_n": m, "ptx498_wilson": wilson(k, m),
                  "siim_internal_auroc": round(float(auc(i.ptx.values, i.score.values)), 4), "siim_internal_n": len(i)}
Path("results/r3").mkdir(parents=True, exist_ok=True)
json.dump(out, open("results/r3/secondary.json", "w"), indent=1)
for n in NAMES:
    a, b = out[f"pb_{n}"], out[f"pg_{n}"]
    print(f"{n:20s} ptx {a['ptx498_sens']:.3f} -> {b['ptx498_sens']:.3f}   internal {a['siim_internal_auroc']:.3f} -> {b['siim_internal_auroc']:.3f}")
