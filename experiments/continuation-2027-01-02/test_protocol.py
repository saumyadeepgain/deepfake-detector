"""Synthetic fixture pytest tests. These intentionally do not validate real data/model accuracy."""
import csv
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import json

import numpy as np
from PIL import Image, ImageOps
from protocol import *
from audit_release import audit

class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root=Path(self.tmp.name)
        self.manifest=self.root/"rows.csv"
    def tearDown(self):self.tmp.cleanup()
    def write(self,rows):
        with self.manifest.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=sorted(REQUIRED));w.writeheader();w.writerows(rows)
    def im(self,name,seed):
        rng=np.random.default_rng(seed);a=rng.integers(0,255,(64,64,3),dtype=np.uint8)
        Image.fromarray(a).save(self.root/name)
    def row(self,name,label=0,source="A",group="g1",generator=None,rights="permitted_for_private_research"):
        return dict(path=name,label=str(label),source=source,generator=generator or ("camera" if label==0 else f"generator-{source}"),group_id=group,provenance="synthetic fixture",rights=rights)
    def fixture_rows(self,n=6):
        rows=[]
        for j,s in enumerate("ABC"):
            for y in (0,1):
                for k in range(n):
                    name=f"{s}-{y}-{k}.png"; self.im(name,1000*j+100*y+k)
                    rows.append(self.row(name,y,s,f"{s}-{y}-{k}"))
        return rows
    def test_exact_dedup_same_group(self):
        self.im("a.png",1);self.im("b.png",1)
        self.write([self.row("a.png"),self.row("b.png")])
        items,info=load_manifest(self.manifest,self.root)
        self.assertEqual(len(items),1);self.assertEqual(info["exact_same_group_skipped"],1)
    def test_exact_conflict(self):
        self.im("a.png",1);self.im("b.png",1)
        self.write([self.row("a.png"),self.row("b.png",group="g2")])
        with self.assertRaisesRegex(ValueError,"Exact duplicate"):load_manifest(self.manifest,self.root)
    def test_near_flip_conflict(self):
        self.im("a.png",1)
        with Image.open(self.root/"a.png") as im:ImageOps.mirror(im).save(self.root/"b.png")
        self.write([self.row("a.png"),self.row("b.png",group="g2")])
        with self.assertRaisesRegex(ValueError,"near duplicate"):load_manifest(self.manifest,self.root)
    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as t:
            f=Path(t)/"out.png";Image.new("RGB",(64,64)).save(f)
            (self.root/"link.png").symlink_to(f)
            self.write([self.row("link.png")])
            with self.assertRaisesRegex(ValueError,"outside data root"):load_manifest(self.manifest,self.root)
    def test_declared_permission_required(self):
        self.im("a.png",1);self.write([self.row("a.png",rights="unknown")])
        with self.assertRaisesRegex(ValueError,"Rights"):load_manifest(self.manifest,self.root)
    def test_source_label_confound_rejected(self):
        rows=self.fixture_rows(4)
        rows=[r for r in rows if not (r["source"]=="A" and r["label"]=="0")]
        self.write(rows);items,_=load_manifest(self.manifest,self.root)
        with self.assertRaisesRegex(ValueError,"both classes"):make_splits(items,"A")
    def test_group_disjoint_and_determinism(self):
        self.write(self.fixture_rows())
        items,_=load_manifest(self.manifest,self.root)
        a=make_splits(items,"C")
        b=make_splits(items,"C")
        keys=["train","selection","calibration","test"]
        for k in keys:self.assertTrue(np.array_equal(a[k],b[k]))
        sets=[{items[i].group for i in a[k]} for k in keys]
        self.assertTrue(all(not sets[i]&sets[j] for i in range(4) for j in range(i)))
        self.assertEqual({items[i].source for i in a["test"]},{"C"})
        self.assertFalse(any(items[i].source=="C" for k in keys[:-1] for i in a[k]))
    def test_outer_group_excluded_from_every_inner_split(self):
        rows=self.fixture_rows()
        rows[0]["group_id"]=next(r["group_id"] for r in rows if r["source"]=="C" and r["label"]=="0")
        self.write(rows);items,_=load_manifest(self.manifest,self.root)
        s=make_splits(items,"C")
        self.assertEqual(s["cross_source_group_rows_excluded"],1)
        self.assertFalse(any(0 in s[k] for k in ["train","selection","calibration"]))
    def test_small_calibration_abstains(self):
        p=[.01,.02,.97,.98];y=[0,0,1,1];g=["a","b","c","d"]
        gate=select_abstention(p,y,g,.05)
        self.assertIsNone(gate["low"]);self.assertIsNone(gate["high"])
        m=score_report(y,p,gate)
        self.assertEqual(m["coverage"],0);self.assertIsNone(m["selective_accuracy"])
    def test_source_class_and_group_balancing(self):
        source=["A","A","A","A","B","B"];label=[0,0,0,1,0,1];grp=["x","x","y","z","u","v"]
        w=balanced_sample_weights(source,label,grp)
        self.assertAlmostEqual(w[0]+w[1],w[2])
        self.assertAlmostEqual(w[0]+w[1]+w[2],w[3])
        self.assertAlmostEqual(w[3],w[4]);self.assertAlmostEqual(w[4],w[5])
    def test_large_group_calibration_and_false_flags(self):
        y=np.repeat([0,1],100);p=np.r_[np.full(100,.01),np.full(100,.99)];g=np.arange(200)
        gate=select_abstention(p,y,g,.05)
        self.assertIsNotNone(gate["low"]);self.assertIsNotNone(gate["high"])
        s=score_report(y,p,gate);self.assertEqual(s["coverage"],1)
        self.assertEqual(s["selective_accuracy"],1)
        self.assertGreater(wilson_upper(0,2),.05)
    def test_release_checkpoint_dimensions_and_transform(self):
        self.im("a.png",1);image=read_image(self.root/"a.png")
        for k in STRESSES:
            f=descriptor(perturb(image,k),extended=True)
            self.assertEqual(f.shape,(2300,));self.assertTrue(np.isfinite(f).all())
        root=Path(__file__).resolve().parents[1]/"source"/"release"
        if root.exists():
            r=audit(root);self.assertEqual(r["metrics_audited"]["pilot"]["n"],128)
            self.assertIsNone(r["new_real_accuracy"])
    def test_full_synthetic_protocol(self):
        self.write(self.fixture_rows(7))
        with patch("protocol.C_VALUES",(.01,)):
            result=run(self.manifest,self.root,max_rows=5000)
        json.dumps(result,allow_nan=False)
        self.assertEqual(result["summary"]["source_count"],3)
        self.assertEqual(result["summary"]["generator_holdout_folds"],3)
        for f in result["folds"].values():
            self.assertEqual(set(f["held_source_metrics"]),set(STRESSES))
            self.assertEqual(f["held_source_metrics"]["clean"]["n"],14)
            self.assertEqual(f["held_source_metrics"]["clean"]["coverage"],0)

if __name__=="__main__":unittest.main(verbosity=2)
