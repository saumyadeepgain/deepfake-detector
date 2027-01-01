"""Bounded PRIVATE academic-research-only DFF checkpoint probe.
No raw image, filename, identity, group token or image hash written/printed.
Official archive ranges only, fail closed on full-object response. Pin repository.
Per-original filename groups are not verified unique people. This is a single-
corpus exploratory fixed-model stress test, not a new independent training score.
The original mixed training used a DFF subset with undocumented sample IDs, so
the probe does not claim fresh holdout for that checkpoint.
"""
import argparse, concurrent.futures, io, json, random, struct, threading, urllib.request, zipfile, zlib
from pathlib import Path,PurePosixPath
import numpy as np
from PIL import Image,ImageOps
from scipy.special import expit
from protocol import spectrum,perturb,STRESSES,fingerprint
from sklearn.metrics import roc_auc_score

REVISION="eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c"
NAMES=("wiki","text2img","inpainting","insight")
BUDGET=48*1024*1024
RANGE_MAX=10*1024*1024
SAMPLE_COUNT=32

class Budget:
    def __init__(self):
        self.used=0;self.lock=threading.Lock()
    def count(self,n):
        with self.lock:
            if self.used+n>BUDGET:raise RuntimeError("Byte budget exceeded")
            self.used+=n

class RemoteArchive(io.RawIOBase):
    def __init__(self,name,budget):
        self.url=f"https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/{REVISION}/{name}.zip"
        self.name=name;self.budget=budget
        req=urllib.request.Request(self.url,method="HEAD",headers={"Accept-Encoding":"identity"})
        with urllib.request.urlopen(req,timeout=20) as r:
            if r.status!=200:raise RuntimeError("HEAD unavailable")
            self.length=int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges")!="bytes":raise RuntimeError("Range support unconfirmed")
            self.direct=r.geturl()
        self.pos=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(offset if whence==0 else self.pos+offset if whence==1 else self.length+offset)
        if self.pos<0:raise ValueError("Negative seek")
        return self.pos
    def range(self,start,end):
        if not 0<=start<=end<self.length:raise ValueError("Range outside archive")
        n=end-start+1
        if n>RANGE_MAX:raise RuntimeError("Oversize range blocked")
        self.budget.count(n)
        req=urllib.request.Request(self.direct,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
        with urllib.request.urlopen(req,timeout=20) as r:
            if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{self.length}":
                raise RuntimeError("Range not respected; full body not read")
            data=r.read(n+1)
            if len(data)!=n:raise RuntimeError("Incorrect range length")
            return data
    def read(self,n=-1):
        n=self.length-self.pos if n<0 else min(n,self.length-self.pos)
        if n<=0:return b""
        data=self.range(self.pos,self.pos+n-1);self.pos+=len(data);return data

def index(name,budget):
    remote=RemoteArchive(name,budget)
    z=zipfile.ZipFile(remote)
    mapping={};collisions=set()
    for e in z.infolist():
        if e.is_dir() or PurePosixPath(e.filename).suffix.lower() not in {".jpg",".jpeg",".png",".webp"}:continue
        # Common source image path may contain personal identifiers; keep in memory
        # only, never use as identity inference or emit it.
        key=PurePosixPath(e.filename).stem
        if key in mapping:collisions.add(key)
        mapping[key]=e
    for key in collisions:mapping.pop(key,None)
    return remote,z,mapping

def decode_member(remote,z,e):
    if e.file_size>12*1024*1024 or e.compress_size>2*1024*1024:raise ValueError("Image member too large")
    # Read one bounded range containing local header, compressed payload and optional
    # descriptor. File length authoritative in central directory. No filesystem unzip.
    n=30+len(e.filename.encode("utf-8"))+4096+e.compress_size
    start=e.header_offset;data=remote.range(start,min(start+n-1,remote.length-1))
    hdr=struct.unpack_from("<4s5H3L2H",data)
    if hdr[0]!=b"PK\x03\x04":raise ValueError("Invalid member header")
    flag=hdr[2];compression=hdr[3];name_len=hdr[-2];extra_len=hdr[-1]
    if flag&1:raise ValueError("Encrypted ZIP member")
    off=30+name_len+extra_len;end=off+e.compress_size
    if end>len(data):raise ValueError("Oversize local extra field")
    raw=data[off:end]
    if compression==0:raw_image=raw
    elif compression==8:
        dec=zlib.decompressobj(-15);raw_image=dec.decompress(raw,e.file_size+1)
        if dec.unconsumed_tail or not dec.eof:raise ValueError("Decompression cap or invalid archive")
    else:raise ValueError("Unsupported compression")
    if len(raw_image)!=e.file_size or (zlib.crc32(raw_image)&0xffffffff)!=e.CRC:raise ValueError("CRC mismatch")
    with Image.open(io.BytesIO(raw_image)) as im:
        if im.width*im.height>16_000_000 or im.width<32 or im.height<32:raise ValueError("Invalid dimensions")
        return ImageOps.exif_transpose(im).convert("RGB").resize((256,256),Image.Resampling.BILINEAR)

def source_index(budget):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        parts=list(ex.map(lambda name:index(name,budget),NAMES))
    inter=set.intersection(*(set(m) for _,_,m in parts))
    # Return counts only.
    return parts,sorted(inter)

def probe(release,output,count=SAMPLE_COUNT):
    budget=Budget();parts,keys=source_index(budget)
    print("archive metadata matched groups",len(keys),"requested count",count,"byte budget",budget.used,flush=True)
    if len(keys)<count:raise ValueError("Insufficient shared archive filename keys")
    rng=random.Random(20270102);selected=rng.sample(keys,count)
    # Each matched group has four images; skip no group selectively by model score.
    tasks=[(i,j,key) for i,key in enumerate(selected) for j in range(4)]
    def load(t):
        i,j,key=t;remote,z,mapping=parts[j]
        return i,j,decode_member(remote,z,mapping[key])
    matrices={};records={};digest_seen=set();group_fps=[];cross_group_near=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i,j,im in ex.map(load,tasks):
            # Avoid any storage of images beyond the process; only retain feature vectors.
            import hashlib
            dg=hashlib.sha256(im.tobytes()).digest()
            if dg in digest_seen:raise ValueError("Exact normalized duplicate found; no results reported")
            digest_seen.add(dg)
            fp=fingerprint(im)
            for prior_i,prior in group_fps:
                if i!=prior_i and min((a^b).bit_count() for a in fp for b in prior)<=4:cross_group_near+=1
            group_fps.append((i,fp))
            records[i,j]={kind:spectrum(perturb(im,kind)) for kind in STRESSES}
            if len(records)%16==0:print("processed",len(records),"bytes",budget.used,flush=True)
    if cross_group_near:raise ValueError("Cross-group perceptual duplicate signal; no evaluation reported")
    # Frozen original checkpoints: no selection/tuning at all.
    for ck in ("vision-spectrum","mixed"):
        with np.load(release/"weights"/(ck+".npz"),allow_pickle=False) as m:
            values={kind:np.asarray([[float(expit(((records[i,j][kind]-m["mean"])/m["scale"])@m["weight"]+m["bias"])) for j in range(4)] for i in range(count)]) for kind in STRESSES}
        report={}
        for j in range(1,4):
            rr={}
            for kind,v in values.items():
                y=np.r_[np.zeros(count,dtype=int),np.ones(count,dtype=int)]
                p=np.r_[v[:,0],v[:,j]]
                pred=p>=.5
                rr[kind]={"n":int(len(y)),"accuracy":float(np.mean(pred==y)),
                          "auc":float(roc_auc_score(y,p)),"false_generated_real_n":int(pred[:count].sum()),
                          "missed_generated_n":int((~pred[count:]).sum())}
            report[NAMES[j]]=rr
        matrices[ck]=report
    report={"scope":"private academic exploratory fixed-checkpoint stress probe",
            "revision":REVISION,"source":"OpenRL/DeepFakeFace","matched_image_groups":count,
            "images":4*count,"all_archives_match_same_filename_keys":len(keys),
            "byte_ranges_requested":budget.used,"byte_cap":BUDGET,
            "dup_check":{"normalized_exact":0,"cross_group_perceptual_near":cross_group_near,"identity_group_verified":False},
            "matrices":matrices,
            "limit":"Matched filename groups do not establish person disjointness. One corpus only, no source generalization. The prior mixed model saw unknown DFF examples, so independence cannot be asserted for it. The original spectrum saw 140K/FFHQ and StyleGAN only according to the release; cross-source identity overlap unknown. No model retraining and no comparison claim to prior samples. Academic research only; no images or identifiers stored or shared."}
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"images":report["images"],"byte_ranges_requested":budget.used,"clean":{ck:{g:res["clean"] for g,res in groups.items()} for ck,groups in matrices.items()}}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true");p.add_argument("--academic-private-only",action="store_true")
    p.add_argument("--count",type=int,default=SAMPLE_COUNT)
    a=p.parse_args()
    if a.output.exists():p.error("Output exists")
    if not a.academic_private_only:p.error("Review academic-only source terms first.")
    if not 8<=a.count<=32:p.error("Bounded sample size 8–32 groups")
    if a.metadata_only:
        b=Budget();r,k=source_index(b)
        data={"revision":REVISION,"source":"OpenRL/DeepFakeFace","archive_counts":dict(zip(NAMES,[len(x[2]) for x in r])),"common_filename_match_count":len(k),"metadata_bytes":b.used}
        a.output.write_text(json.dumps(data,indent=2));print(data)
    else:probe(a.release,a.output,a.count)
