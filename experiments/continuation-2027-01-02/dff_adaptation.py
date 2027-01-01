"""PRIVATE academic-only exploratory held-generator adaptation.
Separate matched filenames, disjoint from dff_probe's fixed cohort. Within
this single corpus, train on two documented generators and 28 matched image
groups, select on 8 groups, calibrate on 8, test the omitted generator AND 20
never-used groups. Group ids are matched original filename stems, not identities.
No raw images, filenames, hashes, checkpoint weights or per-case scores saved.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, random
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from protocol import descriptor,perturb,fingerprint,STRESSES,select_abstention,score_report
from dff_probe import REVISION,NAMES,BUDGET,Budget,source_index,decode_member,SAMPLE_COUNT

ADAPT_COUNT=64
SPLIT=(28,8,8,20)
CANDIDATE_C=(.0003,.001,.01,.1)
ADAPT_SEED=20270103
PROBE_SEED=20270102

def select_keys(keys):
    if len(keys)<SAMPLE_COUNT+ADAPT_COUNT:raise ValueError("Insufficient matched keys")
    prior=set(random.Random(PROBE_SEED).sample(keys,SAMPLE_COUNT))
    pool=[k for k in keys if k not in prior]
    adapt=random.Random(ADAPT_SEED).sample(pool,ADAPT_COUNT)
    assert len(adapt)==len(set(adapt)) and not set(adapt)&prior
    return adapt

def group_indices():
    a=np.arange(ADAPT_COUNT)
    return tuple(np.split(a,np.cumsum(SPLIT)[:-1]))

def pair_data(table,groups,gens):
    x=np.vstack([table[groups,j] for j in gens])
    y=np.repeat([int(j!=0) for j in gens],len(groups))
    g=np.tile(groups,len(gens))
    return x,y,g

def fold(table,held,baseline_scores):
    if held not in (1,2,3):raise ValueError("Bad generator holdout")
    # Held generator never included in train/selection/calibration.
    train,selection,cal,test=group_indices()
    seen=[0]+[j for j in (1,2,3) if j!=held]
    candidates=[];best=None
    for extended in (False,True):
        dim=table["clean"].shape[-1] if extended else 2096
        for augment in (False,True):
            variants=["clean","jpeg70","rescale","blur"] if augment else ["clean"]
            xx=[];yy=[];ww=[]
            for kind in variants:
                x,y,g=pair_data(table[kind][:,:,:dim],train,seen)
                xx.append(x);yy.append(y)
                # For each group a real image and two generated images. Equal total
                # class weight; each repeated synthetic generator gets half real weight.
                ww.append(np.where(y==0,2.,1.))
            x=np.vstack(xx); y=np.concatenate(yy); w=np.concatenate(ww);w/=w.mean()
            sc=StandardScaler().fit(x,sample_weight=w)
            z=sc.transform(x)
            for c in CANDIDATE_C:
                model=LogisticRegression(C=c,max_iter=1500,random_state=ADAPT_SEED).fit(z,y,sample_weight=w)
                losses=[]
                # Validation only: camera + each participating generator pair under fixed shifts.
                for kind in ("clean","jpeg70","rescale"):
                    for j in seen[1:]:
                        xv,yv,_=pair_data(table[kind][:,:,:dim],selection,[0,j])
                        p=model.predict_proba(sc.transform(xv))[:,1]
                        losses.append(log_loss(yv,p,labels=[0,1]))
                candidate={"features":"extended" if extended else "spectrum","augment":augment,"C":c,"worst_selection_loss":float(max(losses))}
                candidates.append(candidate)
                if best is None or max(losses)<best[0]:
                    best=(max(losses),candidate,dim,sc,model)
    _,chosen,dim,sc,model=best
    def logits(kind,groups,gens):
        x,y,g=pair_data(table[kind][:,:,:dim],groups,gens)
        return model.decision_function(sc.transform(x)),y,g
    z,y,g=logits("clean",cal,seen)
    # Balanced calibration by class; these 8 distinct matched groups are far too few to
    # certify 5% error, so fail closed.
    w=np.where(y==0,2.,1.)
    platt=LogisticRegression(C=1.,max_iter=300,random_state=ADAPT_SEED).fit(z.reshape(-1,1),y,sample_weight=w)
    gate=select_abstention(platt.predict_proba(z.reshape(-1,1))[:,1],y,g,0.05)
    metrics={};baseline={}
    for kind in STRESSES:
        z,y,g=logits(kind,test,[0,held])
        probability=platt.predict_proba(z.reshape(-1,1))[:,1]
        raw=expit(z)
        metrics[kind]={"uncalibrated":metric(y,raw),"calibrated":score_report(y,probability,gate)}
        # Both historical weights are frozen; the mixed one may overlap earlier DFF samples.
        baseline[kind]={ck:metric(y,np.concatenate([v[kind][test,0],v[kind][test,held]])) for ck,v in baseline_scores.items()}
    # Paired group bootstrap accuracy delta on CLEAN only, descriptive nominal 95% interval.
    zz,yy,_=logits("clean",test,[0,held]);pc=platt.predict_proba(zz.reshape(-1,1))[:,1]
    old=baseline_scores["vision-spectrum"]["clean"]
    pb=np.r_[old[test,0],old[test,held]]
    pergroup=np.mean(((pc>=.5)==yy).reshape(2,-1),axis=0)-np.mean(((pb>=.5)==yy).reshape(2,-1),axis=0)
    rng=np.random.default_rng(ADAPT_SEED+held);boot=rng.choice(pergroup,(4000,len(pergroup)),replace=True).mean(1)
    return {"held_generator":NAMES[held],"participating_generators":[NAMES[j] for j in seen[1:]],
            "split_group_counts":{"train":len(train),"selection":len(selection),"calibration":len(cal),"test":len(test)},
            "candidate_selected_on_validation":chosen,"selection_candidates":candidates,"gate":gate,
            "test_metrics":metrics,"frozen_baseline_same_test_groups":baseline,
            "paired_clean_calibrated_accuracy_delta_vs_spectrum":{"point":float(pergroup.mean()),"nominal_bootstrap_95":[float(v) for v in np.quantile(boot,[.025,.975])],"unit":"matched original file group; not unique verified person"},
            "limitations":"Exploratory small same-corpus generator holdout. No source generalization; identity overlap remains unverified. Frozen mixed model may have previously trained on DFF rows."}

def metric(y,p):
    y=np.asarray(y);p=np.asarray(p);d=p>=.5
    return {"n":len(y),"accuracy":float(np.mean(d==y)),"auc":float(roc_auc_score(y,p)),"matrix":confusion_matrix(y,d,labels=[0,1]).tolist()}

def run(release,output):
    budget=Budget()
    parts,keys=source_index(budget)
    selected=select_keys(keys)
    print("distinct adaptation groups preselected",len(selected),"metadata bytes",budget.used,flush=True)
    tasks=[(i,j,k) for i,k in enumerate(selected) for j in range(4)]
    def load(t):
        i,j,k=t;remote,z,m=parts[j];return i,j,decode_member(remote,z,m[k])
    records={};hashes=set();group_fps=[];near=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i,j,im in ex.map(load,tasks):
            digest=hashlib.sha256(im.tobytes()).digest()
            if digest in hashes:raise ValueError("Exact normalized duplicate; no result")
            hashes.add(digest);fp=fingerprint(im)
            near+=sum(i!=k and min((a^b).bit_count() for a in fp for b in prior)<=4 for k,prior in group_fps)
            group_fps.append((i,fp))
            records[i,j]={kind:descriptor(perturb(im,kind),extended=True) for kind in STRESSES}
            if len(records)%32==0:print("adaptation images processed",len(records),"bytes",budget.used,flush=True)
    if near:raise ValueError("Cross-group near-duplicate signal; no result")
    table={kind:np.asarray([[records[i,j][kind] for j in range(4)] for i in range(ADAPT_COUNT)]) for kind in STRESSES}
    frozen={}
    for ck in ("vision-spectrum","mixed"):
        with np.load(release/"weights"/(ck+".npz"),allow_pickle=False) as m:
            frozen[ck]={kind:expit(((v[:,:,:2096]-m["mean"])/m["scale"])@m["weight"]+m["bias"]) for kind,v in table.items()}
    folds={}
    for held in (1,2,3):
        f=fold(table,held,frozen);folds[NAMES[held]]=f
        print("completed held-generator fold",NAMES[held],flush=True)
    result={"scope":"private academic exploratory matched-file generator holdout","revision":REVISION,"source":"OpenRL/DeepFakeFace",
            "matched_groups":ADAPT_COUNT,"images":ADAPT_COUNT*4,"fixed_probe_filename_overlap":0,
            "group_split":list(SPLIT),"exact_duplicate_signal":0,"cross_group_near_duplicate_signal":0,"identity_disjoint_verified":False,
            "byte_ranges_requested":budget.used,"byte_cap":BUDGET,"folds":folds,"no_model_weights_saved":True,
            "limits":["All data come from one DFF corpus. Holdout is a generator, not a new external dataset, and matched file groups are not person identifiers.",
                      "20 matched test groups per fold: 20 real and 20 generated images; intervals are descriptive. No broad generalization or deployment claims.",
                      "Prior mixed checkpoint saw undocumented DFF samples; its same-test baseline cannot establish fresh independence. Prior spectrum saw StyleGAN/FFHQ per release; person overlap unverified.",
                      "Candidate selection never sees either held generator or test groups. No reuse of the prior 32-group fixed probe sample. No raw images or group identifiers retained.",
                      "Eight calibration groups cannot establish nominal 5% selective error; fail-closed abstention is expected. No operational threshold or authenticity claim.",
                      "Academic use only (IMDB-WIKI underlying photo terms). No public media or weights."]}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("release",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--academic-private-only",action="store_true")
    a=p.parse_args()
    if a.output.exists():p.error("Output exists")
    if not a.academic_private_only:p.error("Review academic-only terms first")
    run(a.release,a.output)
