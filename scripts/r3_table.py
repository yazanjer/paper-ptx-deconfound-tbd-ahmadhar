"""LaTeX rows of the patient-grouped retraining table (results/r3/cpu.json, results/r3/secondary.json, results/r2/cpu.json)."""
import json

a = json.load(open("results/r2/cpu.json"))["full_cohort"]["models"]
b = json.load(open("results/r3/cpu.json"))["full_cohort"]["models"]
s = json.load(open("results/r3/secondary.json"))
ROWS = [("full", r"\textbf{Proposed (C2+C4)}"), ("no_c4", "C4 only"), ("no_c2", "C2 only"), ("base", "Base (neither)"),
        ("sens_lambda001", r"$\lambda$=0.01 (C2)"), ("sens_lambda1", r"$\lambda$=1.0 (C2)"), None,
        ("bl_unet_r34_kaggle", "U-Net ResNet34"), ("bl_segformer_b2", "SegFormer-B2"), ("bl_groupdro", "Group DRO"),
        ("bl_bandaru_auxcls", r"Aux.\ device classifier"), ("bl_raddino_probe", "RAD-DINO probe"),
        ("bl_raddino_ft", "RAD-DINO fine-tuned")]


def f(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$")


def c(v):
    return f"{f(v[0])} \\ci{{{f(v[1], 2)}}}{{{f(v[2], 2)}}}"


for row in ROWS:
    if row is None:
        print(r"\midrule"); continue
    k, label = row
    m, o, p = b["pg_" + k], a["pb_" + k], s["pg_" + k]
    pre = r"\rowcolor{band}" if k == "full" else ""
    print(f"{pre}{label} & {c(m['auc_abs'])} & {c(m['auc_dev'])} & {c(m['gap'])} & {f(o['gap'][0])} & {c(m['devscore'])} & "
          f"{m['sens_abs_count'][0]}/{m['sens_abs_count'][1]} & {f(p['ptx498_sens'])} \\\\")
