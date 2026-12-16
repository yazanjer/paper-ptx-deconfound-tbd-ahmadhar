"""R3: patient-grouped SIIM-ACR split. Mapped images (pHash -> NEATX ChestX-ray14 patient) are grouped by
connected patient component and assigned with StratifiedGroupKFold (10 folds, seed 0; fold 0 val, folds 1-2
test_internal, rest train), stratified by pneumothorax x device pseudo-label. Components that contain an NIH-test
patient are removed. Unmapped images keep their original split.

    python -I scripts/r3_patient_grouped_split.py . splits_pg/siim.csv
"""
import pandas as pd, numpy as np, sys
from sklearn.model_selection import StratifiedGroupKFold
root=sys.argv[1]
sp=pd.read_csv(f"{root}/splits/siim.csv")
pairs=pd.read_csv(f"{root}/results/r1_inputs/siim_neatx_pairs.csv",dtype={"nih_id":str}); pairs["pat"]=pairs.nih_id.str[:8]
nih=pd.read_csv(f"{root}/splits/nih.csv",dtype={"image_id":str}); nih_test_pat=set(nih[nih.split=="test"].image_id.str[:8])
pos=set(pd.read_csv(f"{root}/results/device_labels/siim_positives_review.csv").image_id)
dev=pd.read_csv(f"{root}/results/device_labels/siim_device_labels.csv").set_index("image_id").device
par={}
def f(x):
    while par.setdefault(x,x)!=x: par[x]=par[par[x]]; x=par[x]
    return x
pm=pairs[["image_id","pat"]].drop_duplicates(); pm=pm[pm.image_id.isin(set(sp.image_id))].copy()
for i,p in pm.values: par[f("I"+i)]=f("P"+p)
pm["comp"]=["C"+f("I"+i) for i in pm.image_id]
bad=set(pm[pm.pat.isin(nih_test_pat)].comp)
m=pm.drop_duplicates("image_id")[["image_id","comp"]]
drop=set(m[m.comp.isin(bad)].image_id); m=m[~m.image_id.isin(drop)].copy()
m["y"]=[ (i in pos)*2+int(dev[i]) for i in m.image_id]
sgk=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=0)
fold=pd.Series(index=m.index,dtype=int)
for k,(_,te) in enumerate(sgk.split(m,m.y,m.comp)): fold.iloc[te]=k
lab={0:"val",1:"test_internal",2:"test_internal"}
m["split"]=[lab.get(int(k),"train") for k in fold]
s=sp.set_index("image_id").split.copy()
s[m.image_id.values]=m.split.values
s=s.drop(index=list(drop))
out=s.reset_index(); out.columns=["image_id","split"]
print("dropped NIH-test-patient images:",len(drop),"mapped reassigned:",len(m),"changed split:",int((sp.set_index('image_id').split.reindex(out.image_id).values!=out.split.values).sum()))
o=out.set_index("image_id"); o["ptx"]=[i in pos for i in o.index]; o["dev"]=dev.reindex(o.index)
print(o.groupby("split").agg(n=("ptx","size"),pos=("ptx","sum"),abs_pos=("ptx",lambda x: int((x & (o.loc[x.index,'dev']==0)).sum()))))
o0=sp.set_index("image_id"); o0["ptx"]=[i in pos for i in o0.index]; o0["dev"]=dev.reindex(o0.index)
print("orig");print(o0.groupby("split").agg(n=("ptx","size"),pos=("ptx","sum"),abs_pos=("ptx",lambda x: int((x & (o0.loc[x.index,'dev']==0)).sum()))))
mm=m.set_index("image_id"); print("components spanning >1 split:", int(mm.groupby("comp").split.nunique().gt(1).sum()))
out.to_csv(sys.argv[2],index=False)
