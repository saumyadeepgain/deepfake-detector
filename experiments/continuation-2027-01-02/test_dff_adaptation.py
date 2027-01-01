"""DFF implementation regression checks on synthetic array/ZIP fixtures only.
No remote archive calls, no real face images and no generalization metric."""
import io, json, unittest, zipfile, random
from unittest.mock import patch
import numpy as np
from PIL import Image
import dff_probe as probe
import dff_adaptation as adapt

class TestDFF(unittest.TestCase):
    def test_disjoint_preselection(self):
        keys=[f"k{i}" for i in range(600)]
        original=set(random.Random(adapt.PROBE_SEED).sample(keys,probe.SAMPLE_COUNT))
        x=adapt.select_keys(keys)
        self.assertEqual(len(x),64)
        self.assertFalse(set(x)&original)
        self.assertEqual(x,adapt.select_keys(keys))
        split=adapt.group_indices()
        self.assertEqual([len(k) for k in split],[28,8,8,20])
        self.assertEqual(len(set().union(*(set(k) for k in split))),64)
    def test_range_reject_no_read_if_full_object(self):
        class Fake:
            status=200
            headers={}
            read_calls=0
            def read(self,*args):self.read_calls+=1;raise AssertionError("must not read full body")
            def __enter__(self):return self
            def __exit__(self,*args):pass
        f=Fake();r=probe.RemoteArchive.__new__(probe.RemoteArchive)
        r.direct="https://example.com/test";r.length=100;r.budget=probe.Budget()
        with patch("urllib.request.urlopen",return_value=f):
            with self.assertRaisesRegex(RuntimeError,"Range not respected"):r.range(10,20)
        self.assertEqual(f.read_calls,0)
    def test_local_synthetic_zip_range_and_crc(self):
        im=Image.new("RGB",(64,64),color=(221,10,51));data=io.BytesIO();im.save(data,"PNG");mem=io.BytesIO()
        with zipfile.ZipFile(mem,"w",compression=zipfile.ZIP_DEFLATED) as z:z.writestr("synthetic.png",data.getvalue())
        blob=mem.getvalue();z=zipfile.ZipFile(io.BytesIO(blob));e=z.getinfo("synthetic.png")
        class R:
            length=len(blob)
            @staticmethod
            def range(a,b):return blob[a:b+1]
        result=probe.decode_member(R(),z,e)
        self.assertEqual(result.size,(256,256)); self.assertEqual(result.getpixel((1,1)),(221,10,51))
        # Corrupt the expected CRC without changing the image content.
        e.CRC=0
        with self.assertRaisesRegex(ValueError,"CRC mismatch"):probe.decode_member(R(),z,e)
    def test_held_generator_feature_poisoning_does_not_affect_selection_or_calibration(self):
        rng=np.random.default_rng(4321)
        base=rng.normal(size=(64,4,2300)).astype(np.float32)
        table={kind:base+rng.normal(scale=.05,size=base.shape).astype(np.float32) for kind in probe.STRESSES}
        frozen={ck:{kind:rng.uniform(0,1,size=(64,4)) for kind in probe.STRESSES} for ck in ("vision-spectrum","mixed")}
        # Corrupt omitted generator data in every non-test group: it must never
        # affect fitted/selected pipeline or output evaluation for unchanged test rows.
        a,b,c,test=adapt.group_indices()
        changed={kind:x.copy() for kind,x in table.items()}
        for x in changed.values():x[np.r_[a,b,c],2,:]+=1e3
        with patch("dff_adaptation.CANDIDATE_C",(.001,)):
            r=adapt.fold(table,2,frozen);r2=adapt.fold(changed,2,frozen)
        self.assertEqual(r,r2)
        self.assertEqual(r["held_generator"],"inpainting")
        self.assertNotIn(r["held_generator"],r["participating_generators"])
        self.assertEqual(r["test_metrics"]["clean"]["calibrated"]["n"],40)
        self.assertEqual(r["test_metrics"]["clean"]["calibrated"]["coverage"],0)
        json.dumps(r,allow_nan=False)

if __name__=="__main__":unittest.main(verbosity=2)
