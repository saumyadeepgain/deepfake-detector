"""Independently audit supplied release metrics and checkpoint inference smoke.
Recomputes accuracy from confusion matrices; only pilot has individual scores.
No raw-face samples are supplied. Synthetic RGB textures are used for numeric
and transform stability stress ONLY; their scores are not classification metrics.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.special import expit
from PIL import Image
from protocol import spectrum,perturb,STRESSES,score_report

def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reported(path):
    return json.loads(path.read_text())
def matrix_audit(row):
    mat=np.asarray(row["matrix"],int)
    n=int(mat.sum());acc=float(np.trace(mat)/n)
    if not np.isclose(acc,row["accuracy"],atol=1e-12):raise AssertionError("Matrix vs accuracy mismatch")
    return {"n":n,"accuracy":acc,"raw_false_flag_real":float(mat[0,1]/mat[0].sum()),
            "raw_missed_generated":float(mat[1,0]/mat[1].sum()),
            "matrix":mat.tolist(),"reported_auc":row.get("auc",row.get("roc_auc")),
            "auc_independently_verified":False}
def audit(base):
    expected={name:digest for digest,name in (line.split("  ",1) for line in (base/"SHA256SUMS").read_text().splitlines())}
    rel=["web/models/vision-results.json","web/models/vision-upgrade.json","web/models/mixed.json",
         "weights/vision-spectrum.npz","weights/mixed.npz"]
    checked={}
    for path in rel:
        digest=checksum(base/path);assert digest==expected[path],path
        checked[path]=digest
    pilot=reported(base/rel[0]);p=np.array(pilot["cases"])
    pm=score_report(p[:,0].astype(int),p[:,1],{"low":None,"high":None})
    assert np.isclose(pm["raw_balanced_accuracy"],pilot["metrics"]["accuracy"])
    assert pm["raw_matrix"]==pilot["metrics"]["matrix"]
    assert np.isclose(pm["auc"],pilot["metrics"]["roc_auc"])
    a=reported(base/rel[1]);m=reported(base/rel[2])
    old={"pilot":{**matrix_audit(pilot["metrics"]),"auc_independently_verified":True},
         "spectrum_in_domain":matrix_audit(a["test"]),
         "spectrum_transfer":matrix_audit(a["transfer"]),
         "mixed_in_domain_original":matrix_audit(m["original"]),
         "mixed_same_participating_external":matrix_audit(m["external"])}
    # Deterministic geometry and noise textures, no human likenesses.
    rng=np.random.default_rng(20270102);yy,xx=np.indices((256,256))
    a0=np.repeat(np.clip(((xx//24+yy//24)%2)*160+35,0,255).astype(np.uint8)[:,:,None],3,2)
    a1=rng.integers(0,256,(256,256,3),dtype=np.uint8)
    a2=np.stack([xx.astype(np.uint8),yy.astype(np.uint8),((xx+yy)//2).astype(np.uint8)],axis=2)
    fixtures=[Image.fromarray(v) for v in [a0,a1,a2]]
    smoke={}
    for relpath in rel[-2:]:
        with np.load(base/relpath,allow_pickle=False) as model:
            for k in ("scale","mean","weight","bias"):assert np.isfinite(model[k]).all()
            assert model["mean"].shape==model["weight"].shape==model["scale"].shape==(2096,)
            assert np.all(model["scale"]>0)
            rows=[]
            for im in fixtures:
                values=[]
                for kind in STRESSES:
                    feat=spectrum(perturb(im,kind))
                    z=((feat-model["mean"])/model["scale"])@model["weight"]+model["bias"]
                    score=float(expit(z));assert np.isfinite(score) and 0<=score<=1
                    values.append(score)
                rows.append({"score_span":max(values)-min(values),
                             "raw_threshold_disagreement":bool(min(values)<.5<=max(values))})
            smoke[Path(relpath).stem]={"fixtures":len(fixtures),"variants":len(STRESSES),
                                     "finite_score_checks":len(fixtures)*len(STRESSES),
                                     "largest_score_span":max(row["score_span"] for row in rows),
                                     "disagreement_fixtures":sum(row["raw_threshold_disagreement"] for row in rows)}
    return {"release_integrity_checks":checked,"metrics_audited":old,
            "smoke_synthetic_nonface":smoke,
            "real_training_rerun":False,"new_real_accuracy":None,
            "explanation":"Release supplies aggregate transfer and mixed results and fitted weights only. No raw image data or source-group identities are supplied; transfer AUC and new accuracy cannot be independently reproduced.",
            "smoke_limitation":"Synthetic non-face textures probe numeric behavior, not performance or calibration. Do not use detector output to authenticate images."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("release",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("Output already exists")
    a.output.write_text(json.dumps(audit(a.release),indent=2,allow_nan=False)+"\n")
