"""Local, offline, research-only deepfake detector protocol.

Inputs: CSV manifest with image path, binary label, source/domain identifier,
generator, identity/group identifier, provenance, and explicit rights.
Uses no network, saves aggregate metrics only, never identifies a person.
An unknown identity is not evidence of disjoint identities. Require a supplied
group id, and reject any duplicate or near-duplicate pair assigned different
groups. The user must verify group ids and data permission independently.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from scipy.fft import dctn, rfft2
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Limit image load size; this is an offline command, not an upload endpoint.
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
WINDOW = np.outer(np.hanning(256),np.hanning(256)).astype(np.float32)
C_VALUES = (0.001, 0.01, 0.1, 1.0)
STRESSES = ("clean", "jpeg70", "jpeg35", "rescale", "blur", "mirror")
REQUIRED = {"path", "label", "source", "generator", "group_id", "provenance", "rights"}

@dataclass
class Item:
    image: Image.Image
    label: int
    source: str
    generator: str
    group: str
    digest: str
    fingerprints: tuple[int, ...]


def read_image(path: Path) -> Image.Image:
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Missing file or image byte limit exceeded.")
    with Image.open(path) as image:
        if image.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Only JPEG, PNG and WebP are supported.")
        if image.width * image.height > MAX_PIXELS or image.width < 32 or image.height < 32:
            raise ValueError("Image dimensions outside approved limits.")
        if getattr(image,"n_frames",1) != 1:
            raise ValueError("Animated images are not supported.")
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB").resize((256,256),Image.Resampling.BILINEAR)


def fingerprint(image: Image.Image) -> tuple[int, ...]:
    """Perceptual hash at 8x8 low DCT frequencies, plus horizontal flip.
    Conservative duplicate screen; not a face recognition or identity method."""
    values=[]
    for im in (image,ImageOps.mirror(image)):
        arr=np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
        block=dctn(arr,norm="ortho")[:8,:8].reshape(-1)
        # Exclude DC. Near matches can be excessive on simple images by design.
        mask=block[1:]>np.median(block[1:])
        h=0
        for bit in mask:
            h=(h<<1)|int(bit)
        values.append(h)
    return tuple(values)


class BKTree:
    """Near-duplicate search in Hamming metric."""
    def __init__(self): self.root=None
    def add(self, h: int, row: int):
        if self.root is None:
            self.root=[h,[row],{}];return
        node=self.root
        while True:
            d=(h^node[0]).bit_count()
            if not d: node[1].append(row);return
            if d not in node[2]: node[2][d]=[h,[row],{}];return
            node=node[2][d]
    def search(self,h:int,k:int):
        if self.root is None:return set()
        todo=[self.root];out=set()
        while todo:
            node=todo.pop()
            d=(h^node[0]).bit_count()
            if d<=k:out.update(node[1])
            todo.extend(v for edge,v in node[2].items() if d-k<=edge<=d+k)
        return out


def load_manifest(manifest: Path, data_root: Path, max_rows: int=5000, near_distance:int=4):
    """Verify data permission declarations, paths and hashes; no raw records returned
    outside this process. Group ids must be stable across sources for the same known
    subject/session/duplicate family. Identical hashes in the same group and label
    are deduplicated; conflicting labels or cross-group similar images fail closed."""
    data_root=data_root.resolve()
    items=[]; exact={}; tree=BKTree(); skipped=0; near_same_group=0
    if not 0<=near_distance<=8: raise ValueError("near_distance outside range")
    with manifest.open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("Manifest missing required columns.")
        for index,row in enumerate(reader,1):
            if index>max_rows: raise ValueError("Manifest exceeds row limit.")
            if any(not (row.get(c) or "").strip() for c in REQUIRED):
                raise ValueError("Manifest has missing evidence.")
            # An explicit assertion is required; not a legal verification.
            if row["rights"].strip() != "permitted_for_private_research":
                raise ValueError("Rights declaration missing or unrecognized.")
            source=row["source"].strip(); generator=row["generator"].strip()
            group=row["group_id"].strip()
            if any(len(v)>120 for v in (source,generator,group)) or group.lower() in {"unknown","none","na","n/a","?"}:
                raise ValueError("Group/source evidence invalid.")
            if row["label"].strip() not in ("0","1"):
                raise ValueError("Binary labels must be 0 or 1.")
            label=int(row["label"].strip())
            if (label==0 and generator!="camera") or (label==1 and generator=="camera"):
                raise ValueError("Inconsistent label/generator.")
            rel=Path(row["path"])
            if rel.is_absolute():
                raise ValueError("Manifest paths must be relative.")
            safe=(data_root/rel).resolve()
            if not safe.is_relative_to(data_root):
                raise ValueError("Path outside data root.")
            im=read_image(safe)
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in exact:
                prev=items[exact[digest]]
                if prev.group!=group or prev.label!=label or prev.source!=source or prev.generator!=generator:
                    raise ValueError("Exact duplicate assigned conflicting group, label, generator or source.")
                skipped+=1;continue
            p_hash=fingerprint(im)
            hits=set().union(*(tree.search(h,near_distance) for h in p_hash))
            for j in hits:
                prev=items[j]
                if prev.group!=group:
                    raise ValueError("Potential near duplicate crosses declared groups; review before evaluation.")
                near_same_group+=1
            i=len(items)
            items.append(Item(im,label,source,generator,group,digest,p_hash))
            exact[digest]=i
            for h in set(p_hash):tree.add(h,i)
    if not items:raise ValueError("Empty permitted dataset.")
    return items, {"unique_decoded_images":len(items),"exact_same_group_skipped":skipped,
                   "same_group_near_pairs":near_same_group,
                   "near_hash_distance":near_distance,
                   "identity_verified":False,
                   "identity_limitation":"Group IDs are supplied metadata; no biometric matching or identity audit is implied."}


def perturb(im:Image.Image, kind:str):
    if kind=="clean":return im
    if kind.startswith("jpeg"):
        buf=io.BytesIO()
        im.save(buf,"JPEG",quality=int(kind[4:]),subsampling=2)
        buf.seek(0)
        with Image.open(buf) as t:return t.convert("RGB")
    if kind=="rescale":
        return im.resize((128,128),Image.Resampling.BICUBIC).resize((256,256),Image.Resampling.BILINEAR)
    if kind=="blur":return im.filter(ImageFilter.GaussianBlur(0.7))
    if kind=="mirror":return ImageOps.mirror(im)
    raise ValueError("Unknown stress variant")


def spectrum(im:Image.Image):
    """Exactly reproduce the release's 2096-dimensional frequency descriptor."""
    gray=np.asarray(im.convert("L"),dtype=np.float32)
    centered=gray-gray.mean()
    power=np.log1p(np.abs(rfft2(centered*WINDOW,workers=1)))
    folded=(power[1:129,1:]+power[-1:-129:-1,1:])/2
    tiles=folded.reshape(32,4,32,4)
    means=tiles.mean(axis=(1,3))
    harmonics=np.arange(8,129,8)
    axis=np.stack([power[0,harmonics],power[harmonics,0],power[harmonics,harmonics]])
    peaks=tiles.max(axis=(1,3))-means
    return np.concatenate([means.ravel(),peaks.ravel(),axis.ravel()]).astype(np.float32)


def residual(im:Image.Image):
    """Candidate augmentation to spectrum: contrast-normalized radial and local
    differences. A candidate, not proven generator-invariant."""
    rgb=np.asarray(im,dtype=np.float32)/255.
    f=[]
    for c in [rgb.mean(axis=-1),rgb[:,:,0]-rgb[:,:,1],rgb[:,:,2]-rgb[:,:,1]]:
        c=c-c.mean()
        c=c/max(float(c.std()),1e-4)
        for delta in (1,2,4):
            for d in (c[:,delta:]-c[:,:-delta],c[delta:,:]-c[:-delta,:]):
                a=np.abs(d)
                f.extend([a.mean(),a.std(),*np.quantile(a,[.1,.5,.9,.99])])
        p=np.log1p(np.abs(rfft2(c*WINDOW,workers=1)))
        r=np.sqrt(np.minimum(np.arange(256),256-np.arange(256))[:,None]**2 + np.arange(129)[None,:]**2)
        for a,b in zip(range(0,128,8),range(8,136,8)):
            v=p[(r>=a)&(r<b)]
            f.extend([v.mean(),v.std()])
    return np.asarray(f,dtype=np.float32)


def descriptor(im,extended=False):
    a=spectrum(im)
    return np.concatenate([a,residual(im)]) if extended else a


def make_splits(items: list[Item],held_source:str,seed:int=42):
    """Outer leave-one-source-out; all other source data touching held source groups
    is removed. Inner training/selection/calibration use complete groups."""
    sources={x.source for x in items}
    if len(sources)<3:raise ValueError("At least 3 independently documented domains required.")
    if held_source not in sources:raise ValueError("Unknown held source")
    for s in sources:
        if {x.label for x in items if x.source==s}!={0,1}: raise ValueError("Each source must contain both classes; source-label confounding.")
    if len({x.generator for x in items if x.label==1})<2:
        raise ValueError("At least two generated-image generator groups required.")
    test=np.array([i for i,x in enumerate(items) if x.source==held_source],dtype=int)
    test_groups={items[i].group for i in test}
    pool=[i for i,x in enumerate(items) if x.source!=held_source and x.group not in test_groups]
    removed=sum(x.source!=held_source and x.group in test_groups for x in items)
    groups=sorted({items[i].group for i in pool})
    def cells(idx):
        return {(items[i].source,items[i].label) for i in idx}
    expected={(s,y) for s in sources-{held_source} for y in (0,1)}
    if len(groups)<12 or cells(pool)!=expected:
        raise ValueError("Insufficient disjoint training domains/groups after outer exclusions.")
    rng=np.random.default_rng(seed)
    desired=(.6,.2,.2)
    best=None
    for _ in range(256):
        ordered=rng.permutation(groups)
        n=len(groups);a=max(1,round(n*desired[0]));b=max(a+1,round(n*(desired[0]+desired[1])))
        if b>=n:continue
        membership={g:k for k,seq in enumerate((ordered[:a],ordered[a:b],ordered[b:])) for g in seq}
        idx=[np.array([i for i in pool if membership[items[i].group]==k],dtype=int) for k in range(3)]
        if any(cells(x)!=expected for x in idx):continue
        # Robust class/source-balanced split, constrained to groups. No score use.
        def err(seq,k):
            return sum(abs(sum(items[i].source==s and items[i].label==y for i in seq) /
                           sum(items[i].source==s and items[i].label==y for i in pool)-desired[k]) for s,y in expected)
        loss=sum(err(x,k) for k,x in enumerate(idx))
        if best is None or loss<best[0]:best=loss,idx
    if best is None:raise ValueError("Cannot stratify groups without breaking them.")
    sets=[{items[i].group for i in z} for z in [*best[1],test]]
    assert all(not sets[i]&sets[j] for i in range(4) for j in range(i))
    return {"train":best[1][0],"selection":best[1][1],"calibration":best[1][2],
            "test":test,"cross_source_group_rows_excluded":removed}


def wilson_upper(k,n,z=1.96):
    if n<=0:return 1.
    p=k/n;return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def select_abstention(p,y,group,target=0.05):
    """Calibrate a triage gate only from calibration identities/groups. A group
    incurs an error if ANY of its examples of that class is wrongly labelled.
    Wilson interval is nominal exploratory, not a simultaneous confidence claim.
    If no threshold meets the bound, abstain on that side."""
    if not 0<target<1:raise ValueError("Bad target")
    p=np.asarray(p);y=np.asarray(y);g=np.asarray(group)
    def stats(th,side):
        real_label=1-side
        actual_groups=np.unique(g[y==real_label])
        flagged=(p>=th) if side else (p<=th)
        count=sum(np.any(flagged & (g==v) & (y==real_label)) for v in actual_groups)
        return int(count),len(actual_groups),wilson_upper(count,len(actual_groups))
    high_candidates=np.linspace(.5,.999,101)
    low_candidates=np.linspace(.001,.499,101)
    high=next((float(t) for t in high_candidates if stats(t,1)[2]<=target and np.any((p>=t)&(y==1))),None)
    low=next((float(t) for t in low_candidates[::-1] if stats(t,0)[2]<=target and np.any((p<=t)&(y==0))),None)
    return {"low":low,"high":high,"target_error_upper":target,
            "high_calibration_real_group_stats":stats(high,1) if high is not None else None,
            "low_calibration_generated_group_stats":stats(low,0) if low is not None else None}


def decisions(p,gate):
    p=np.asarray(p);d=np.full(len(p),-1,dtype=int)
    if gate["high"] is not None:d[p>=gate["high"]]=1
    if gate["low"] is not None:d[p<=gate["low"]]=0
    return d


def score_report(y,p,gate):
    y=np.asarray(y);p=np.asarray(p);d=decisions(p,gate)
    valid=d>=0
    mat=confusion_matrix(y,p>=.5,labels=[0,1]).tolist()
    def div(a,b):return float(a/b) if b else None
    return {"n":len(y),"positive_count":int(y.sum()),"raw_balanced_accuracy":float(balanced_accuracy_score(y,p>=.5)) if len(set(y))==2 else None,
            "auc":float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            "brier":float(np.mean((p-y)**2)), "raw_matrix":mat,
            "coverage":float(valid.mean()),"selective_accuracy":div(np.count_nonzero(d[valid]==y[valid]),valid.sum()),
            "false_generated_flag_rate_real":div(np.count_nonzero((d==1)&(y==0)),np.count_nonzero(y==0)),
            "false_real_flag_rate_generated":div(np.count_nonzero((d==0)&(y==1)),np.count_nonzero(y==1)),
            "abstain_count":int((~valid).sum())}


def balanced_sample_weights(source,labels,groups):
    """Give each observed source/class equal total weight, then equal weight per
    supplied group within that cell. Each image in a repeated group shares its
    group's weight, controlling imbalance before perturbation duplication."""
    source=np.asarray(source);labels=np.asarray(labels);groups=np.asarray(groups)
    w=np.ones(len(labels),dtype=float)
    for name in np.unique(source):
        for label in np.unique(labels[source==name]):
            cell=(source==name)&(labels==label)
            gs=np.unique(groups[cell])
            for group in gs:
                mask=cell&(groups==group)
                w[mask]=1./(len(gs)*np.count_nonzero(mask))
    return w/w.mean()


def fit_fold(items,ids,Xbase,Xext,seed,error_target):
    train,selection,cal,test=[ids[x] for x in ("train","selection","calibration","test")]
    y=np.array([x.label for x in items])
    source=np.array([x.source for x in items]);g=np.array([x.group for x in items])
    best=None; candidates=[]
    for extended,table in [(False,Xbase),(True,Xext)]:
        for augment in [False,True]:
            variants=["clean","jpeg70","rescale","blur"] if augment else ["clean"]
            ax=np.vstack([table[k][train] for k in variants]); ay=np.tile(y[train],len(variants))
            samplew=np.tile(balanced_sample_weights(source[train],y[train],g[train]),len(variants))
            scaler=StandardScaler().fit(ax,sample_weight=samplew)
            xx=scaler.transform(ax)
            for c in C_VALUES:
                model=LogisticRegression(C=c,max_iter=1200,random_state=seed).fit(xx,ay,sample_weight=samplew)
                # worst-domain and worst-variant log loss; never sees outer test or calibration.
                losses=[]
                for kind in ["clean","jpeg70","rescale"]:
                    p=model.predict_proba(scaler.transform(table[kind][selection]))[:,1]
                    for name in np.unique(source[selection]):
                        mask=source[selection]==name
                        losses.append(log_loss(y[selection][mask],p[mask],labels=[0,1]))
                worst=max(losses)
                desc={"features":"extended" if extended else "spectrum","augment":augment,"group_source_class_balanced_fit":True,"C":c,"worst_selection_logloss":float(worst)}
                candidates.append(desc)
                if best is None or worst<best[0]:best=(worst,desc,table,scaler,model)
    _,selected,table,scaler,model=best
    def logit(kind,index):return model.decision_function(scaler.transform(table[kind][index]))
    # Fit independent Platt calibration on clean calibration data only.
    z=logit("clean",cal)
    platt=LogisticRegression(C=1.,max_iter=300,random_state=seed).fit(z.reshape(-1,1),y[cal])
    def probability(kind,index):return platt.predict_proba(logit(kind,index).reshape(-1,1))[:,1]
    gate=select_abstention(probability("clean",cal),y[cal],g[cal],error_target)
    results={kind:score_report(y[test],probability(kind,test),gate) for kind in STRESSES}
    # Per generator descriptive rows. AUC may be undefined for one-class subsets.
    generators=np.array([x.generator for x in items])
    gen_reports={}
    for name in sorted(set(generators[test])):
        mask=generators[test]==name
        gen_reports[name]=score_report(y[test][mask],probability("clean",test)[mask],gate)
    train_gen=set(generators[train])
    unseen=sorted(set(generators[test])-train_gen-{"camera"})
    return {"counts":{n:len(ids[n]) for n in ("train","selection","calibration","test")},
            "unique_group_counts":{n:len(set(g[ids[n]])) for n in ("train","selection","calibration","test")},
            "excluded_cross_source_group_rows":ids["cross_source_group_rows_excluded"],
            "candidates":candidates,"selected":selected,"gate":gate,
            "held_source_metrics":results,"generator_metrics":gen_reports,
            "source_holdout":True,"unseen_generator_in_test":unseen,
            "generator_holdout":bool(unseen) and len(unseen)==len(set(generators[test])-{"camera"}),
            "caveat":"Generator holdout describes supplied labels, not source identity or guaranteed performance on other generators."}


def run(manifest,root,error_target=.05,seed=42,max_rows=5000):
    items,audit=load_manifest(manifest,root,max_rows)
    sources=sorted({x.source for x in items})
    splits={s:make_splits(items,s,seed) for s in sources}
    # All transforms generated from original image in its already assigned group.
    # Precompute descriptors only, no persistent raw data caches.
    base={};ext={}
    for kind in STRESSES:
        f=np.stack([descriptor(perturb(x.image,kind),extended=True) for x in items])
        ext[kind]=f
        base[kind]=f[:,:2096]
    folds={s:fit_fold(items,splits[s],base,ext,seed,error_target) for s in sources}
    return {"kind":"research-only-leave-one-source-out", "audit":audit,"seed":seed,
            "summary":{"source_count":len(sources),
                       "dataset_permission":"user-supplied declaration only",
                       "generator_holdout_folds":sum(f["generator_holdout"] for f in folds.values()),
                       "no_deployment_approval":True},
            "folds":folds,
            "limitations":["No person identity inference. Group declarations require review; pHash cannot detect all overlaps.",
                           "Source holdout is not necessarily generator holdout. No image authentication claim.",
                           "Calibration thresholds target nominal group error estimates; distribution shifts and multiple threshold searches invalidate guarantee.",
                           "Do not compare these metrics with earlier experiments on different test samples.",
                           "This evaluates generated-vs-camera still images, not video manipulation or all deepfake types."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True);p.add_argument("--acknowledge-permitted-data",action="store_true")
    p.add_argument("--target-error",type=float,default=.05);p.add_argument("--max-rows",type=int,default=5000)
    a=p.parse_args()
    if not a.acknowledge_permitted_data:p.error("Review rights, group provenance and consent; then acknowledge permitted data.")
    if a.report.exists():p.error("Report already exists; choose an unused filename.")
    if not 0<a.target_error<1 or not 1<=a.max_rows<=5000:p.error("Invalid target or row limit.")
    result=run(a.manifest,a.data_root,a.target_error,max_rows=a.max_rows)
    a.report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
