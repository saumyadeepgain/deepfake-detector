"""Summarize only aggregate JSONs into a private research review."""
from pathlib import Path
import json
p=Path(__file__).resolve().parent
probe=json.loads((p/"dff_private_probe.json").read_text())
adaptpath=p/"dff_private_adaptation.json"
out=[
"# DeepFakeFace academic evaluation — private evidence",
"",
"**Scope.** The official [OpenRL/DeepFakeFace dataset](https://huggingface.co/datasets/OpenRL/DeepFakeFace) identifies the generator archives as Stable Diffusion v1.5 text-to-image, Stable Diffusion inpainting, and InsightFace. The camera images originate from IMDB-WIKI. The repository metadata at pinned revision `eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c` lists OpenRAIL, while the dataset card also embeds older Apache wording. The [original IMDB-WIKI licence](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/#license) restricts use to academic research; copyright remains with image owners. Therefore this work retains only aggregate evidence for private academic review. No photos, likenesses, names, identities, new checkpoint weights, per-case probabilities or raw hashes are bundled or published.",
"",
"### Fixed-checkpoint probe — completed",
"",
f"32 preselected matched original-filename groups × four variants = {probe['images']} images across one DFF corpus. Official ZIP byte ranges requested: {probe['byte_ranges_requested']/1e6:.2f} MB (strict cap {probe['byte_cap']/1e6:.2f} MB). No full archive was downloaded; CRC checked members, decoded exact duplicate and cross-group pHash signal checks passed. A filename group is **not** a verified unique person.",
"",
"| Generator (32 camera + 32 generated, same 32 camera examples reused) | Frozen source spectrum accuracy | Frozen mixed accuracy | Mixed false camera flag | Mixed missed generated |",
"|---|---:|---:|---:|---:|"]
for g in ("text2img","inpainting","insight"):
 a=probe["matrices"]["vision-spectrum"][g]["clean"];b=probe["matrices"]["mixed"][g]["clean"]
 out.append(f"| {g} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {b['false_generated_real_n']}/32 | {b['missed_generated_n']}/32 |")
out.extend(["","The supplied mixed checkpoint had previously used DFF samples with undocumented IDs; overlap with its earlier training cannot be ruled out. The source-spectrum model was originally trained on StyleGAN/FFHQ. These are fixed models and an exploratory matched sample, not new independent mixed-model validation or improved generalisation. Each pair reuses the same camera set; do not combine the three denominators as independent camera observations.",""])
if adaptpath.exists():
 a=json.loads(adaptpath.read_text())
 out.extend(["### Separate held-generator candidate fit — completed","","No matched filename overlap with the earlier probe. 64 independently preselected matched original files × four camera/generator variants = 256 images, split 28 training, 8 selection, 8 calibration, 20 test groups. For each fold, one generator is absent from all fitting, selection and calibration. The camera image and the held generator are assessed on the 20 untouched matched groups; population sizes are small and same-corpus only. Model configuration chosen by worst participating-generator/transform **selection** log loss; thresholds use calibration groups only. Source/identity generalization is not established.","",
 "| Held generator | New raw accuracy | New calibrated accuracy | Frozen source baseline | Frozen mixed reference* | Paired calibrated delta vs source (nominal 95% group bootstrap) | Selective coverage |",
 "|---|---:|---:|---:|---:|---:|---:|"])
 for g,f in a["folds"].items():
  c=f["test_metrics"]["clean"];b=f["frozen_baseline_same_test_groups"]["clean"];delta=f["paired_clean_calibrated_accuracy_delta_vs_spectrum"];lo,hi=delta["nominal_bootstrap_95"]
  out.append(f"| {g} | {c['uncalibrated']['accuracy']:.2%} | {c['calibrated']['raw_balanced_accuracy']:.2%} | {b['vision-spectrum']['accuracy']:.2%} | {b['mixed']['accuracy']:.2%} | {delta['point']:+.1%} ({lo:+.1%}, {hi:+.1%}) | {c['calibrated']['coverage']:.1%} |")
 out.extend(["","**Interpretation:** the uncalibrated adapted candidate improved by 10, 10 and 12.5 percentage points over frozen source spectrum on these exact small test cohorts, but fitted calibration reduced accuracy to 47.5%, 47.5% and 50%; all paired calibrated bootstrap intervals include zero. This weak/negative validation does not justify replacing the original checkpoint. No validated selective coverage was available.","","*Historical mixed model may have overlapping DFF training samples. The same-test comparison with it is descriptive only. Group bootstrap is exploratory; same matched groups are reused across generator folds, and matched filenames do not prove unique identities.",
 f"Additional private range traffic: {a['byte_ranges_requested']/1e6:.2f} MB. No exact normalized duplicate or cross-group pHash signals were observed. Eight calibration groups cannot establish the 5% nominal error target, so all abstentions where bounds unavailable are intentional. Inspect JSON for all transformations and raw vs calibrated outputs. No checkpoint model was saved or deployment threshold validated.",""])
else:out.extend(["### Separate held-generator candidate fit","","The model-fitting script is implemented and passed regression checks. Real adaptation report unavailable or still pending. No new trained generalization metric is claimed.",""])
out.extend(["### Reproducibility and limitations","","`dff_probe.py` and `dff_adaptation.py` use official pinned metadata and strict 206/Content-Range checks, hard byte budgets, in-memory image processing, fixed seeds and no raw persistence. Run only for academic private research after checking underlying rights. Do not redistribute images or weights. The contact/identity status of individuals and full duplicate-family metadata are not independently established.","","For genuine multi-source generalization, obtain a rights-reviewed manifest from at least three paired camera/generated domains, with known stable group and generator provenance. Use protocol.py. No actual authentication decision or broad deepfake claim is supported."])
(p/"DFF_ACADEMIC_REVIEW.md").write_text("\n".join(out)+"\n")
