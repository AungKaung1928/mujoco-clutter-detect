# mujoco-clutter-detect: full results

Every step, finding and measurement behind the short [README](../README.md). Tested against `runs/*.json` by `test_readme.py`.

fp32 end to end on 8 threads: **1.20 ms** against the classical 2.13 ms, mAP identical through ONNX Runtime (0.9127 on the same 500 images).

**Re-timed in one process (2026-11-21).** The classical 2.13 ms and the INT8 1.38 ms above come from different sessions. Timed together on one thread, the same 200 `hard/val` images, 10 interleaved rounds (`edge_vs_classical.py` → `runs/edge_vs_classical.json`): classical 1.80 ms, INT8 model only 1.56 ms, INT8 end to end (normalise, model, decode, threshold) 1.94 ms, fp32 model 3.85 ms. Two more runs on 2026-11-23 with the same command (`runs/edge_vs_classical_r2.json`, `_r3`, load 0.68 / 0.77): classical 1.65 / 1.70 ms, INT8 model 1.39 / 1.41 ms, INT8 end to end 1.81 / 1.81 ms. Two untracked runs on 2026-11-21 gave the same order. Over the three tracked runs INT8 is 13–17 % faster than the classical pipeline as a model, but end to end on one thread it is 6–10 % slower; "under the classical 2.13 ms with room to spare" does not hold when both are timed together. The accuracy gap (0.91 vs 0.53 mAP) is unchanged.

**The same detector in C++ (2026-11-22).** `cpp/detect_ort.cpp` runs the INT8 graph through the ONNX Runtime C++ API and does normalise, decode (3×3 peak keep, top 10, offset and size) and threshold in plain C++. Built against the same ORT 1.30.0 as the Python wheel, 1 thread, batch 1, the first 200 `hard/val` images, 5 interleaved rounds against Python's `onnx_predict` (`cpp/bench.py` → `runs/cpp_ort.json`). All 2,000 top-10 rows (1,134 above the 0.02 threshold) match Python exactly (max difference 0.0). The INT8 heatmap needed one fix first: it sits on a few dozen levels, so 144 of 200 images have a tie at the 10th score and `torch.topk` may pick any tied cell; the reference now breaks ties by cell index, and rows above the tie must equal `detector.decode`'s. Median per image, model only: C++ 1.158 ms, Python 1.222 ms. End to end: C++ 1.260 ms, Python 1.609 ms; decode alone is 0.047 ms in C++. So the end-to-end overhead over the model drops from 0.39 ms to 0.10 ms. An untracked repeat run gave 1.258 against 1.510 ms. p99 is 5.3–6.0 ms on both sides: the laptop was shared.

**C++ against the classical pipeline, same session (2026-11-22).** `cpp/bench.py --classical` adds `bgsub+ws` to the same interleaved rounds and times it per image like the other two (median per image; the re-timing note above uses per-round means). 1 thread, `taskset -c 0`, other jobs on the laptop (load 2.3–2.8). Three runs (`runs/cpp_ort_classical.json`, `_r2`, `_r3`): C++ INT8 end to end 1.502 / 1.492 / 1.508 ms, classical 1.510 / 1.516 / 1.635 ms, Python INT8 end to end 1.746 / 1.778 / 1.825 ms. In C++ the detector is at or under the classical pipeline's time at 0.91 against 0.53 mAP; the end-to-end loss in the re-timing note is the Python wrapper. Three more on 2026-11-23 at load 1.0–1.3, `taskset -c 2` (`_r4`, `_r5`, `_r6`): C++ 1.389 / 1.367 / 1.658 ms, classical 1.502 / 1.454 / 1.786 ms, Python 1.657 / 1.638 / 1.982 ms. C++ was under classical in all six runs, by 0.5–7.8 % under load and 6.0–7.5 % at low load; absolute times move up to 20 % between runs, the gap inside a run does not: a small, consistent win.

**Key points**

- **Detector beats the fitted classical pipeline by 0.38 mAP.** 0.9107 vs 0.5322 with a hand-written AP@[.5:.95] harness (29 paper-derived cases) on exact segmentation-buffer labels; per-class spread falls 0.304 → 0.006 and recall on objects under half visible goes 0.000 → 0.910 (n = 53).
- **Static INT8 turns the one-thread loss into a win, as model time.** 3.57 → 1.38 ms at −0.0010 mAP, 2.6×, under the classical 2.13 ms (timed in one process with decode included it is 1.94 vs 1.80 ms, see the re-timing note above), every class within 0.0015 and recall under half visible unchanged at 0.910; 1.52 → 0.61 ms on four threads.
- **Randomised appearance transfers, augmentation does not.** An `easy`-trained detector drops 0.9013 → 0.1465 under appearance shift (detection rate 0.29); photometric augmentation recovers only to 0.5214; on top of the randomiser it adds +0.0007 for 33 % more training time, and the randomised model loses only 0.005 going back to `easy`.
- **Pruning is the wrong tool here (negative result).** 25 / 50 % of channels buy 20 / 32 % less latency (2.84 / 2.42 ms) for −0.019 / −0.065 mAP after fine-tuning; pruned 50 % + INT8 reaches 1.25 ms, under 10 % faster than INT8 alone, for seven points of mAP.
- **Limits.** Only 10 % of objects are occluded and 0.6 % past half, so mAP is not occlusion-stressed; the first latency run, taken right after a 96-min training, was 21–37 % slower on 8 threads and discarded (both files kept); one x86 thread under ONNX Runtime is not a Jetson number.


## Why the camera moved

Block 1's camera looked straight down. That view has an exact affine pixel↔world
map, which is why it was the right choice for pose regression — but it makes
detection degenerate. Objects resting on a flat table cannot overlap in a
top-down image, so there is no occlusion, no perspective, and no depth-dependent
scale. A detector trained there would learn none of the three things that make
detection hard.

So the scene now carries two cameras:

| camera | pose | used for |
|---|---|---|
| `top` | 0.45 m directly overhead | label verification, and the world-frame coordinates blocks 4–6 need |
| `tilt` | 39° elevation, 0.54 m out | the detection task itself |

Keeping both costs nothing and sets up block 5: train under one camera pose,
evaluate under another, and report the gap.

## Why the labels are exact

The boxes are not annotated and not projected by hand. Each scene is rendered
twice — once for RGB, once with `enable_segmentation_rendering()` — and the second
pass returns, per pixel, which geom won it. A tight box around an instance mask is
therefore already correct under perspective, already correct for the silhouette of
a rotated box, and already correct about what is hidden behind what.

This is the concrete reason robot-learning work starts in simulation. The label is
not produced by a human, it is read out of the renderer.

### The occlusion label needs a second pass

The segmentation buffer says which object won each pixel. It cannot say how many
pixels an object *would* have had alone, which is what `visible_frac` needs. So
each object is re-rendered with the others parked outside the frame, and the two
counts are divided.

That is N extra renders per scene and it dominates the cost, so it is skipped for
any object whose visible box intersects no other visible box — such an object is
provably unoccluded. In practice this cuts the second pass to 2.19 renders per scene
instead of 4.50 (`hard/train`; corrected 2026-12-28: this said about 2.6 instead of 4.7).

## Task decisions

- **Only the box carries a yaw label.** A sphere has no observable orientation and
  a cylinder's rotation about z is unobservable too. `yaw_rad` is `NaN` for both.
- **Box yaw is sampled in [0°, 90°)**, block 1's fold: a square-topped box is only
  observable modulo 90°. The label is stored raw in `yaw_rad` for later pose work;
  no detector head regresses it (heads: heatmap, size, offset, `detector.py`).
- **192 px, not 128.** Objects median ≈ 28 px on a side. At 128 px they would be
  ≈ 19 px, below the COCO "small object" threshold, and the task would be measuring
  the renderer rather than the detector.
- **Objects are placed, not simulated.** No `mj_step`, no dynamics. Bodies are
  static and their pose, shape, size and colour are written directly into `mjModel`
  before `mj_forward`. One XML covers every class.

## Scene contract (frozen — later blocks depend on it)

| | |
|---|---|
| table plane | z = 0, half-size 1.5 m |
| object centres | ±0.12 m square, ≥ 0.075 m apart |
| object size | 0.018–0.040 m half-extent (box y = x × 0.85–1.15) |
| image | 192 × 192 RGB |
| regimes | `easy` (fixed appearance) / `hard` (randomised hue, table, light) |

The table plane is 1.5 m, not 0.5 m, because the tilted camera's top frame ray only
meets the ground 1.15 m out. A smaller plane leaves a constant black band across the
top of every image — dead pixels, and a trivial cue for the network to latch onto.



## Steps

1. **Scene + dataset + label verification** — done.
2. **a** — hand-written COCO-style AP@[.5:.95] harness — done. **b** — classical
   CV baseline with a fitted score — done, mAP 0.532 on `hard`. Metric before
   baseline, baseline before model.
3. **Anchor-free detector** (heatmap + size + offset) — done, mAP 0.911 on `hard`
   against the baseline's 0.532. The heatmap head is the direct generalisation of
   block 1's soft-argmax, which won there at 5× fewer parameters.
4. **Augmentation ablation** — done. 2×4 grid, one budget. Photometric augmentation
   on top of the simulator's own randomisation buys **+0.0007 mAP** — nothing — and
   recovers only about half of the `easy`→`hard` gap when the randomiser is absent.
   Training on the randomised regime is what transfers.
5. **ONNX export and latency** — done. mAP identical through ONNX Runtime; **1.20 ms**
   end to end on 8 threads against the classical pipeline's 2.13 ms. Block 1's
   "runtime is the cost" finding holds only in part, and the first measurement
   had to be thrown away — both recorded below.
6. **Edge-AI: INT8 and pruning** — done, measured 2026-09-23. Static
   post-training INT8 through ONNX Runtime, three calibration methods: **1.38 ms on
   one thread at −0.0010 mAP**, under the classical 2.13 ms that step 5 lost to.
   Structured channel pruning with the channels physically removed costs 0.019 /
   0.065 mAP for 20 / 32 % less latency, so it is the wrong tool here. One
   mAP-versus-latency figure on a single thread holds every graph.


## Reproducing

From a fresh clone.

```bash
git clone <this repo URL>
cd mujoco-clutter-detect
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple -r requirements.txt

python gen_dataset.py --regime hard --n 200 --smoke   # smallest useful run
python gen_dataset.py --regime hard --n 12000
python gen_dataset.py --regime easy --n 12000
python view_dataset.py --regime hard --n 12           # -> out/labels.png

nice -n 10 python train_det.py --regime hard --epochs 25 \
    --save runs/det_hard_none.json --ckpt runs/det_hard_none.pt     # step 3, ~35 min
nice -n 10 python run_ablation.py --epochs 12 --fit-n 6000 \
    --out runs/ablation.json                                        # step 4, ~95 min
nice -n 10 python export_onnx.py --ckpt runs/det_hard_none.pt \
    --regime hard --save runs/onnx.json                             # step 5, ~5 min, idle box only
nice -n 10 python quantize.py --calib 200                           # step 6a, ~3 min, idle box only
nice -n 10 python prune.py --ratios 0.25 0.5 --finetune-epochs 3 --int8   # step 6b, ~15 min
python edge_curve.py --out out/edge_curve.png                       # step 6c, seconds
```

Everything the README quotes is tracked: `runs/*.json` (metrics), `runs/log_*.txt`
(per-epoch transcripts), `runs/detector.onnx`, and both checkpoints. Only `data/`
(2.9 GB) has to be regenerated.

Or check the claims without regenerating anything:

```bash
./verify.sh
```

Or in a container, which runs the three test files that need no data (the AP
metric, the target encoding, the step-6 checks):

```bash
docker build -t mujoco-clutter-detect . && docker run --rm mujoco-clutter-detect
```

Image built on 2026-09-23 and its default command passed inside it (15 AP cases, 7 detector tests and 7 step-6 tests), image size 1.97 GB.

`verify.sh` defaults `MUJOCO_GL` to `glfw` and pins the thread count, because
both change the numbers. Override either if your machine wants a different
rendering backend.

Tiered on purpose. The first two tiers need no dataset and no weights — they run
the 29 hand-computed AP cases and the encode/decode inverse check, which are the
two places a silent bug would invalidate every number below. They take under a
minute; tier 3 adds the step-6 checks (INT8 round trip, pruning rewiring exactness)
and also needs no data. The later tiers need `data/` (2.9 GB, gitignored) and `runs/*.pt`, and
say how to regenerate them rather than failing.


## Results

Filled in as each step lands.

### Step 1 — dataset

Four splits, 192 px, camera `tilt`, generated 2026-09-05. 2.9 GB total.
`test_readme.py` checks the `hard/val` row against the evaluation's visibility counts, and recounts all four rows from
the label files when `data/` is there. The `dropped` and `img/s` columns come from generation logs that are not tracked in `runs/`.

| split | images | objects | obj/img | dropped | occluded <0.9 | <0.5 | img/s |
|---|---|---|---|---|---|---|---|
| `hard/train` | 12000 | 53961 | 4.50 | 5 | 10.0% | 0.6% | 111.1 |
| `hard/val` | 2000 | 8992 | 4.50 | 0 | 10.2% | 0.6% | 115.1 |
| `easy/train` | 12000 | 53835 | 4.49 | 6 | 10.1% | 0.5% | 106.4 |
| `easy/val` | 2000 | 9049 | 4.52 | 0 | 9.8% | 0.5% | 103.6 |

Each class is within 1.2 percentage points of one third in every split (corrected
2026-12-27: this said "within 1%"; boxes are 34.5 % of `hard/val`). Box size (sqrt area) median
28.4 px, p5 18.5, p95 43.5 — small objects by COCO's convention, which is the
regime worth measuring.

**Cost.** 108 s for 12000 images. Throughput ran 111 → 104 img/s across four
consecutive runs, a 7% decline, under the 20% band that block 1's training loop
flags as a sustained-power limit. So this is not throttled and the numbers are
real. Rendering is single-threaded (llvmpipe under WSLg); the 8 available threads
are idle throughout, which is why dataset size is never the constraint on this box.

**The occlusion-pruning optimisation paid.** Naively, `visible_frac` costs one
solo re-render per object: 4.50 per image. Skipping objects whose visible box
intersects no other visible box brought that to 2.19 — 51% of the second-pass
renders removed, 35% off the total. The pruning is exact, not an approximation:
an object that overlaps nothing in the image cannot have been occluded by
anything.

**Known limitation, stated before any detector result.** Only 10% of objects are
occluded at all and 0.6% are occluded past half. That is what a 39° elevation and
a 0.075 m minimum separation produce. So mAP measured here is *not* stressed by
occlusion, and any claim that the detector "handles occlusion" would be
unsupported by this dataset. If step 3 shows occlusion matters, the honest fix is
a lower camera or a smaller separation, and a regenerated set — not a softer
claim.


### Step 2a — the AP metric

`pycocotools` is one import away and is deliberately not used. Every question
about a detector's score comes back to what `ap.py` does; calling a library teaches
none of it. Semantics follow pycocotools closely enough to be comparable, and the places
they differ are marked in the source.

**29 hand-computed unit cases** in `test_ap.py`. Every expected value is derived
on paper, not captured from a previous run — a test that records whatever the
code happened to print proves only that the code is deterministic. Three of them
are worth stating because they are counter-intuitive and each one is a real bug
this catches:

| case | AP@0.5 | why |
|---|---|---|
| 1 gt, 1 hit, then 1 false positive | **1.000** | the FP arrives *after* recall 1.0, so no recall level was ever achievable at lower precision. It costs nothing. |
| the same FP placed *before* the hit | **0.500** | identical detections, identical recall, half the AP |
| 1 of 2 objects found, no FPs | **0.5050** | not 0.5 — 51 of the 101 recall levels are reachable, so it is 51/101 |

Plus: matching is greedy and cannot cross images; a duplicate detection is a
false positive and is only paid for when it outranks a later true positive
(0.835 vs 1.000); the IoU threshold is inclusive; a class absent from the data
gives `NaN` and is excluded from the mean rather than scored 0.

**Ignore semantics get their own test** because stratified AP depends entirely on
them. Ground truth outside a stratum is marked *ignore*, not deleted. Deleting it
turns every correct detection of an out-of-stratum object into a false positive:
the test shows the same data scoring **1.000 with ignore and 0.500 with
deletion**.

**End-to-end on `hard/val`** (2000 images, 8992 objects). A metric with known
inputs has known outputs, which is what makes these checks worth anything:

| input | mAP | expected |
|---|---|---|
| ground truth fed back as detections | **1.0000** | exactly 1 |
| correct boxes, classes shuffled | 0.1130 | ≈ 1/9: precision 1/3 × recall 1/3 |
| random boxes, correct classes | 0.0000 | 0 |
| keep 75% / 50% / 25% of the hits | 0.7492 / 0.4983 / 0.2541 | ≈ the fraction kept |

Controlled degradation — shifting every box by *d* px in x gives IoU exactly
`(w-d)/(w+d)`:

| shift | predicted IoU (w=28) | mAP | AP50 |
|---|---|---|---|
| 0 px | 1.000 | 1.0000 | 1.0000 |
| 2 px | 0.867 | 0.7309 | 1.0000 |
| 4 px | 0.750 | 0.4639 | 1.0000 |
| 7 px | 0.600 | 0.1415 | 0.6873 |
| 12 px | 0.400 | 0.0057 | 0.0480 |

AP50 survives a 4 px shift untouched while mAP has already lost half its value.
That gap *is* the argument for reporting AP@[.5:.95] — AP50 cannot see
localisation quality at all.

**Score ranking is worth as much as box quality.** Ground truth plus an equal
number of random false positives, the same box set both times, only the ranking
swapped:

| ranking | mAP |
|---|---|
| hits scored above the misses | **1.0000** |
| hits scored below the misses | **0.5000** |

Same boxes, same recall, half the AP. A detector whose confidence does not rank
its own hits above its own misses is scored as though it missed them. This is why
step 2b's classical baseline needs a *real* score and not a constant 1.0.

**Two stratification decisions:**

- **Size bands are terciles of this dataset, not COCO's 32 px / 96 px.** Those
  absolute cut-offs were chosen for ~640 px images. At 192 px every object here
  is "small" and the stratification would carry no information. Terciles at 25.5
  and 31.9 px show what a single number hides: a uniform 3 px shift costs
  mAP 0.517 on the smallest third against 0.701 on the largest, because IoU is
  scale-relative (printed by `sanity_ap.py`; not saved in `runs/sanity_ap.json`).
- **Visibility bands report recall, not AP.** A visibility band can be applied to
  ground truth but not to a detection — the detector never says how occluded it
  thought an object was. So unmatched detections cannot be attributed to a band,
  precision is undefined, and an "AP for heavily occluded objects" computed this
  way would be an artefact of where the *other* bands' false positives landed.

**Cost:** 436 ms for 2000 images × 8992 objects × 3 classes × 10 IoU thresholds.
IoU is built once per image and reused across all ten thresholds, which is the
only optimisation the metric needs.


### Step 2b — classical baseline

Built before the network, not after it, because block 1 showed a carelessly built
baseline inflates the model's apparent win — there, half the CNN's advantage was
a single calibration scalar the baseline had never been given. So this one gets
everything a classical pipeline can fairly have, including a fitted classifier.

Pipeline: estimate the table per image → threshold the residual → split touching
regions → nine shape features per region → multinomial logistic regression for
class and confidence. The classifier is **linear on hand-designed features**,
which is what the classical convention is (a linear model on HOG, on SIFT, on
shape moments). Making it an MLP would quietly turn the baseline into a small
neural network and destroy the comparison it exists for. A fourth class,
background, lets it suppress its own false positives — a hand-built objectness.

**Nothing is thresholded before AP.** AP integrates over every score cut-off, so
discarding low-confidence detections in advance only removes recall the metric
would have credited.

**All tuning was done on `train` and reported on `val`.** Choosing the watershed's
peak-smoothing on the split you then report is exactly how a baseline gets
silently inflated.

#### Results, `val`, 2000 images

| method | regime | mAP | AP50 | AP75 | agnostic mAP | det rate | ms/img |
|---|---|---|---|---|---|---|---|
| otsu | easy | 0.4460 | 0.5178 | 0.4488 | 0.5138 | 0.5482 | 0.36 |
| otsu | **hard** | **0.1430** | 0.2182 | 0.1401 | 0.1699 | 0.2316 | 0.19 |
| bgsub | easy | 0.5002 | 0.5639 | 0.4962 | 0.5307 | 0.5524 | 1.04 |
| bgsub | hard | 0.4114 | 0.4979 | 0.4128 | 0.4761 | 0.5251 | 1.12 |
| bgsub+ws | easy | 0.5895 | 0.7672 | 0.5853 | 0.6658 | 0.7164 | 1.88 |
| **bgsub+ws** | **hard** | **0.5322** | 0.6979 | 0.5637 | 0.6108 | 0.6847 | 2.02 |

#### Four findings

**1. A repair applied to something that is not broken is damage.**

The numbers in this finding come from a development run on `val` whose output is not
tracked in `runs/`, so `test_readme.py` does not re-check them.

`bgsub` alone leaves a *bimodal* error distribution: 47.3% of objects recovered at
IoU ≥ 0.9, and 38.6% below 0.5 because touching objects merge into one region. The
obvious fix — distance-transform watershed — made things worse when applied to
every region:

| | reg/img | det rate | agnostic mAP | IoU ≥ 0.9 | IoU < 0.5 |
|---|---|---|---|---|---|
| `bgsub` | 3.40 | 0.5211 | 0.3746 | 47.3% | 38.6% |
| watershed on **every** region | 4.29 | 0.4933 | 0.3004 | **6.3%** | 25.0% |
| watershed on **multi-seed regions only** | 4.29 | **0.7067** | **0.5525** | **52.6%** | **14.1%** |

Running the watershed everywhere redraws the boundary of regions that were already
correct, and the near-perfect tier collapsed from 47.3% to 6.3% while the merged
tier only fell from 38.6% to 25.0%. Counting the distance-transform seeds inside
each connected region first, and leaving single-seed regions untouched, keeps the
good tier *and* fixes the merges: **det rate 0.52 → 0.71, agnostic mAP 0.37 →
0.55.** A parameter sweep would never have found this — the sweep converged
towards "split less", which was the wrong axis entirely.

**2. A wrong prior still returns an answer.** Global Otsu on greyscale is a
reasonable-looking method: objects and table differ in brightness, so split the
histogram. Under `easy` it scores mAP 0.446. Under `hard`, where table value is
uniform(0.25, 0.85) and object value uniform(0.45, 1.0), the two distributions
overlap and the split lands inside the objects — mAP **0.143**, a 3.1× collapse,
detection rate 0.232. It never raised an error. It returned a mask every time, and
its per-class numbers on `hard` (box 0.091) read like a weak detector rather than
a broken one. This is block 1's finding 1 reproduced in a different task: report
detection rate beside accuracy, always.

The robust segmenter degrades 18% (`bgsub`, 0.500 → 0.411) and the full pipeline
10% (`bgsub+ws`, 0.590 → 0.532) across the same appearance shift.

**3. Classification is the bottleneck, not localisation.** On `hard`, `bgsub+ws`
scores class-agnostic AP50 **0.823** against class-aware AP50 **0.698**. The boxes
are in the right place; the label on them is wrong 15% of the time. Per class:

| class | AP@[.5:.95] |
|---|---|
| sphere | 0.695 |
| cylinder | 0.510 |
| box | 0.391 |

A sphere's silhouette is a circle from every direction, so nine shape features
describe it completely. A box's silhouette under a tilted camera changes with
yaw, and at 28 px there is not enough of it left for a linear rule. That gap is
the specific thing a learned feature extractor should close in step 3, and it is
now measured rather than assumed.

**4. Occlusion is where the classical pipeline stops, not degrades.** Recall at
IoU 0.5, by how much of the object is visible:

| visible | n | recall |
|---|---|---|
| ≥ 0.9 | 8078 | 0.785 |
| 0.5 – 0.9 | 861 | 0.348 |
| < 0.5 | 53 | **0.000** |

Not a slope — a cliff. A partially hidden object has the wrong silhouette, so
every shape feature it produces is wrong at once. Step 1 flagged that this
dataset has only 10% occluded objects and 0.6% heavily occluded, so this costs
little mAP here; it is recorded because it is the failure a learned detector is
supposed to fix, and because the honest way to test that claim later is to
regenerate the dataset with a lower camera.

**Cost:** 2.02 ms/img for the full pipeline, single-threaded. Block 1's CNN ran at
0.65 ms under PyTorch eager and 0.23 ms under ONNX Runtime (0.36 and 0.22 ms when it was
timed again on 2027-01-01), so the classical pipeline is not the cheap option either.

Qualitative output in `out/detections.png`: boxes land on objects cleanly, and
the visible errors are class flips and near-zero confidences on ambiguous boxes —
consistent with finding 3.



### Step 3 — anchor-free detector

The heatmap head is the direct generalisation of block 1's spatial soft-argmax. Soft-argmax reduces a feature map to *one* expected location, which is exactly why it cannot be used here: there are three to six objects and one expectation cannot describe them. The generalisation is to stop reducing the map at all — keep it at stride 4 (48×48 for a 192 px input), predict a per-class centre heatmap on it, and read every local maximum instead of the mean. Size and offset ride along as two more heads on the same feature map.

380,631 parameters. Trained on 10,500 images with 1,500 held out of *train* to watch for divergence; **`val` was touched exactly once, at the very end**. 25 epochs, Adam + OneCycle, 37 min at 90–128 img/s on 8 threads. (Corrected 2026-12-24: this said 34 min at 112–128 img/s, and two lines below said a 34-minute run; `runs/det_hard_none.json` gives 2,229 s for the 25 epochs with their 5 checks on the tune split, and the slowest epoch in `runs/log_hard_none.txt` ran at 90 img/s.)

Three details that are load-bearing rather than decorative:

- **The heatmap bias starts at −4.6** (p = 0.01). 99.8% of the 2304 cells in a target map are zeros. Initialised at p = 0.5 the loss is dominated by pushing background down and the first epochs are wasted.
- **3×3 max-pool is the NMS.** Not an approximation here: `MIN_SEP` = 0.075 m guarantees no two object centres land in the same cell, so peak-picking is exact and there is no IoU-based suppression anywhere in the pipeline.
- **The Gaussian radius uses the *larger* quadratic root**, which is what the CornerNet/CenterNet reference implementations do and what the algebra does *not* call for. The smaller root was implemented first and measured: at stride 4, a 28 px object is 7 cells across and the smaller root gives r = 0.57, which floors to 0 and collapses the soft target back to a single hot pixel — destroying the only thing it exists for. The larger root gives r = 1.91. The discrepancy is recorded in `detector.py` rather than quietly papered over.

Encode and decode were verified as exact inverses *before* any training, the same discipline `ap.py` got in step 2a. This bug class does not crash. It trains to a low loss and puts the boxes in the wrong place.

#### Results, hard/val, 2000 images

| metric | classical `bgsub+ws` | detector | change |
|---|---|---|---|
| mAP@[.5:.95] | 0.5322 | **0.9107** | +0.378 |
| AP50 | 0.6979 | 0.9899 | +0.292 |
| AP75 | 0.5637 | 0.9896 | +0.426 |
| class-agnostic mAP | 0.6108 | 0.9099 | +0.299 |
| detection rate @.5 | 0.6847 | 0.9433 | +0.259 |
| latency | **2.02 ms** | 3.87 ms | 1.9× *slower* |

*Latency row measured in-process, directly after a 37-minute training run. Step 5
re-measures both columns on an idle box: 2.13 ms against 2.93 ms (eager, 8 threads,
decode included), i.e. 1.4× slower, not 1.9×. The rest of this table is unaffected —
mAP does not depend on how hot the CPU was.*

#### Five findings

**1. The classification gap closed, which is the thing step 2b predicted.** The baseline's per-class spread was the interesting part of step 2b: a linear model on nine shape features handled spheres (0.695) and failed on boxes (0.391), because a sphere's silhouette is a circle from every direction while a box's changes with yaw and there is not enough of it left at 28 px for a linear rule.

| class | classical | detector |
|---|---|---|
| box | 0.391 | 0.914 |
| cylinder | 0.510 | 0.910 |
| sphere | 0.695 | 0.908 |
| spread | **0.304** | **0.006** |

The learned extractor does not just score higher, it scores *evenly*. The class that was hardest for hand-designed features is now indistinguishable from the easiest. That was a stated prediction before training, and it is now measured rather than assumed.

**2. The occlusion cliff is gone — with a caveat that matters more than the number.** Recall at IoU 0.5, by visible fraction:

| visible | n | classical | detector |
|---|---|---|---|
| ≥ 0.9 | 8078 | 0.785 | 1.000 |
| 0.5 – 0.9 | 861 | 0.348 | 0.999 |
| < 0.5 | 53 | **0.000** | **0.910** |

The classical pipeline stopped dead below half visibility: a partially hidden object has the wrong silhouette, so every shape feature it produces is wrong at once. A centre heatmap has no such coupling — the centre of a half-occluded object is still a centre, and the size head regresses the full extent from partial evidence.

The caveat: **n = 53**. That is 0.6% of the dataset, and 0.910 on 53 samples carries about ±0.04 at one sigma. Step 1 flagged this before any detector existed — a 39° elevation and a 0.075 m minimum separation simply do not produce much occlusion. So the honest claim is narrow: *the specific failure mode that stops the classical pipeline does not appear here*. It is not evidence that this detector is robust to heavy occlusion in general. Testing that properly needs a lower camera and a smaller separation, and a regenerated dataset — which is a block 5 job, not a softer sentence here.

**3. Localisation is essentially exact, and AP75 is where it shows.** AP75 0.9896 against AP50 0.9899 — a 0.0003 gap. The baseline lost 0.134 between the same two thresholds. Step 2a's shift table gives the reading: a uniform 4 px error leaves AP50 at 1.000 while mAP has already fallen to 0.464, so AP50 alone cannot see localisation at all. The offset head is what buys this; `test_detector.py` measures it at 2.00 px of centre error on the worst-case box, which at stride 4 is exactly the quantisation it exists to undo.

**4. The learned detector is slower, not faster.** 3.87 ms against the classical pipeline's 2.02 ms, single image, PyTorch eager, decode included. Worth stating plainly because the convenient story would be that the network wins on every axis and it does not. Block 1 found the same shape of result and then found the cause: runtime, not architecture. Eager PyTorch ran 0.65 ms there and ONNX Runtime ran 0.23 ms on the same weights, a 2.8× gap that had nothing to do with the model (timed again on 2027-01-01: 1.6×, see the note under finding 1 of step 5). Step 5 tests whether that holds again.

**5. Small objects still cost, and the ordering is the expected one.** By size tercile: 0.805 (< 25.5 px), 0.854 (25.5–31.9 px), 0.884 (> 31.9 px). IoU is scale-relative, so a fixed pixel error costs a small box more — the same effect step 2a demonstrated by shifting every box 3 px and watching the smallest tercile lose more mAP than the largest. Output stride 4 means centres quantise to 4 px cells, which is 16% of a 25 px object and 9% of a 43 px one. The offset head removes most of that, and the residual 0.079 spread is what is left.

**6. The decode's assumptions hold on this data (`decode_checks.py`, `runs/decode_checks.json`, measured 2026-12-23).** No two labelled objects share a centre cell, and no two of one class sit in neighbouring cells: 0 pairs among 53,961 train and 8,992 val objects, so the 3×3 peak keep suppresses no real object. Labels encoded and decoded again score mAP 1.0000 (8,992 of 8,992 boxes come back): the grid, the top 10 and the 8 target slots lose nothing before learning. Tied peaks are an INT8 effect only: on `hard/val` the fp32 graph has 0 pairs of neighbouring kept peaks with exactly equal score, the static INT8 graph 60. Breaking those ties by cell index removes 56 detections and moves INT8 mAP from 0.9097 to 0.9093, so ties do not explain the INT8 drop and the decode stays as it is.

Qualitative output in `out/cnn_detections.png`: each row pairs the image (dashed white ground truth, solid coloured predictions) with the centre heatmap the boxes were read from. An average cannot show a failure mode, it can only tell you one exists.

### Step 4 — augmentation against domain randomisation

The question, stated before the runs: photometric augmentation exists because real
datasets are captured under one set of lights and deployed under another. The
`hard` regime already randomises object hue, table shade, light position and light
intensity at render time. Does augmentation add anything the randomiser does not
already cover?

Two regimes × four augmentations, **one identical budget per cell**: 6000 training
images, 12 epochs, same seed, same schedule. Every model is scored on *both* val
splits, so each row has an in-distribution number and a cross-regime number. The
`easy`→`hard` column is the sim-to-real question in miniature: `easy` is a
simulator nobody randomised, `hard` is the world it has to survive. 96.4 minutes
total, eight cells, serial, 8 threads.

| trained on | aug | `easy` val | `hard` val | train s |
|---|---|---|---|---|
| easy | none | 0.9013 | **0.1465** | 595 |
| easy | photo | 0.8945 | 0.5214 | 783 |
| easy | geom | 0.9093 | 0.1808 | 608 |
| easy | both | 0.9060 | 0.5065 | 737 |
| hard | none | 0.8683 | 0.8735 | 589 |
| hard | photo | 0.8643 | 0.8742 | 782 |
| hard | geom | **0.8844** | **0.8893** | 648 |
| hard | both | 0.8806 | 0.8857 | 839 |

For scale, the full-budget step 3 models (10 500 images, 20–25 epochs): `easy/none`
scores 0.9278 on `easy` and **0.1798** on `hard`; `hard/none` scores 0.9107 on `hard`.

#### Six findings

**1. The gap is appearance, and it is a cliff, not a slope.** A detector trained on
fixed appearance scores 0.90 on what it saw and **0.15** when the table colour and
the light move. Detection rate falls to 0.29 — it does not misclassify seven objects
in ten, it fails to see them. Nothing about the geometry, the camera, the object
shapes or the sizes changed between the two columns. This is the number the whole
track is about: a policy trained in an un-randomised simulator meets the real world
in exactly this way, and the failure is silent — no error, just boxes missing.

**2. Photometric augmentation recovers about half of the gap and stops.** 0.147 → 0.521,
still 0.35 short of simply training on `hard` (0.873). The mechanism is visible in
what each one varies. Augmentation perturbs the *whole image* with one brightness,
one contrast, one gamma, one channel gain — a global nuisance model. The randomiser
gives every object its own hue and moves the light source, which changes the
shading *direction* on every face. Augmentation is a hand-written model of the
nuisance; the randomiser samples the nuisance itself. A model cannot be augmented
towards a variation nobody wrote down.

**3. Geometric augmentation does nothing across the gap.** 0.147 → 0.181, within
the noise of a single seed. Flip and translation add placement diversity, and
placement was never the problem — the two regimes share one camera and one
placement distribution. An augmentation only buys invariance along the axis it
perturbs, and the gap here is on a different axis. Worth stating because the
default recipe applies everything at once and then cannot say which part worked.

**4. On top of the randomiser, photometric augmentation buys nothing.** `hard/none`
0.8735, `hard/photo` 0.8742: **+0.0007**, for 33% more training time (the
augmentation runs in numpy in the main process, `num_workers=0`). That is the
answer to the question step 4 was set up to ask. The randomiser already covers the
axis photometric augmentation would add, so the augmentation is redundant with it.
Every hour on an augmentation pipeline for a randomised simulator is an hour on
nothing — and block 5's bigger randomiser should be built knowing that.

Geometric augmentation *does* add +0.016 within `hard` (0.8735 → 0.8893) and
+0.008 within `easy`. Single seed, so suggestive rather than proven, but the
direction is the expected one for a 6000-image dataset: flip and shift are extra
placements, which the randomiser only samples 6000 times.

**5. The randomised model transfers to the fixed regime for free.** `hard/none`
loses **0.005** going to `easy` (0.8735 → 0.8683). `easy/none` loses **0.75** going
the other way. The asymmetry is the entire argument for domain randomisation: the
randomised distribution *contains* the fixed one, so a model trained on it has
already seen the fixed regime as a special case. Nothing was tuned for `easy` and
nothing needed to be.

**6. More data does not close an appearance gap.** The full-budget `easy/none`
model saw 75% more images and 67% more epochs than the ablation cell and gained
+0.026 on `easy` — and **+0.033** on `hard`, from 0.147 to 0.180. Coverage of the
distribution is what transfers, not the number of samples drawn from the wrong
one. When a model fails out of distribution, "collect more data" is only the
right answer if the new data comes from somewhere new.

**Cost.** 96.4 min for eight cells. Photometric cells run at ~75% of the
throughput of the others (783 s vs 595 s) because per-sample numpy augmentation
is done in the training process; with the finding in 4, that cost was never worth
removing.



### Step 5 — ONNX export and what the runtime is actually worth

Export first, verify second, time third. An export that is 3× faster and 2% wrong
is not an optimisation, and a max-abs-diff on the raw tensors is not a proof: a
small logit drift can move a heatmap peak by one cell and change a box. So the
check is end to end — full detections through the ONNX graph, scored by the same
`ap.py`, against the PyTorch model on the same images.

| check | result |
|---|---|
| max \|torch − onnx\| per head | heatmap 2.4e-6, size 1.1e-5, offset 4.8e-6 |
| mAP, first 500 `hard/val` images, PyTorch | 0.9127 |
| mAP, same 500 images, ONNX Runtime | **0.9127** |
| graph | 1.53 MB, 380 631 params, opset 17, batch fixed at 1 |

(0.9127 is on a 500-image subset; the 0.9107 in step 3 is the full 2000. Different
sample, not a different model.) Batch is fixed at 1 deliberately: an edge camera
delivers one frame at a time, and a graph exported for the shape it will see is the
graph the runtime can plan for.

#### Latency, `hard/val`, batch 1, 200 images, idle box

Measured 2026-09-06, 1-minute load 0.30, no other Python process, `nice -n 10`.
Decode (3×3 max-pool NMS + top-k + gather) is 0.18 ms and runtime-independent; it
is added to every row because a heatmap is not a detection.

| runtime | threads | model ms | end to end ms | vs classical 2.13 ms |
|---|---|---|---|---|
| ONNX Runtime | 8 | 1.01 | **1.20** | **1.8× faster** |
| ONNX Runtime | 4 | 1.12 | 1.30 | 1.6× faster |
| PyTorch eager | 4 | 2.54 | 2.72 | 0.78× |
| PyTorch eager | 8 | 2.75 | 2.93 | 0.73× |
| ONNX Runtime | 1 | 3.69 | 3.87 | 0.55× |
| PyTorch eager | 1 | 5.14 | 5.33 | 0.40× |

The classical `bgsub+ws` pipeline was re-timed in the same session: 2.13 ms
(2.02 ms in step 2b, +5%; it is single-threaded and far less sensitive to the box).

#### Five findings

**1. The runtime is worth 2.7× at 8 threads — and 1.4× at one.** Block 1 found
ONNX Runtime on *one* thread beating PyTorch eager on *eight* (0.23 ms vs 0.65 ms).
That does not repeat here: ORT on one thread is 3.69 ms, eager on eight is 2.75.
The difference is the model. Block 1's network was 27k parameters with a 16×16
output — per-op dispatch overhead was most of the time, and a runtime that removes
overhead removes most of the time. This one is 14× larger with a 48×48×7 output at
stride 4; the convolutions themselves are the cost, and they cost the same
arithmetic in either runtime. The refined rule: **the runtime dominates when the
model is small enough to be overhead-bound; once it is compute-bound, the thread
budget matters as much as the engine.** Block 1's number was true and its
generalisation was not.

*Block 1 timed again, 2027-01-01* (mujoco-cube-pose-cnn, `runs/latency.json` and `runs/latency_1thread.json`): 0.22 ms on
one ONNX Runtime thread against 0.36 ms for eager on eight, so the order is the same but the gap is 1.6×, not 2.8×. On equal
thread counts the runtime saves that network 2.8× on eight threads and 2.1× on one; this one 2.7× and 1.4×.

**2. Four threads is the knee, and eight is worse for eager.** ORT: 3.69 → 1.12 →
1.01 ms for 1 → 4 → 8 threads. 3.3× from the first four, 9% from the next four.
PyTorch eager on 8 threads (2.75) is *slower* than on 4 (2.54): thread
oversubscription on a batch-1 forward costs more than the parallelism returns. A
ROS 2 node given 4 cores gets essentially everything this model can deliver; a
node given 1 core is 1.8× slower than the classical pipeline it was supposed to
replace. The deployment question is not "how fast is the detector" but "how fast
is the detector on the cores it will actually be given" — and that number can be
on either side of the baseline.

**3. Decode is 15% of the end-to-end latency at the best setting.** 0.18 ms against
1.01 ms of model. It is pure PyTorch tensor ops on a (3, 48, 48) map and does not
shrink with the runtime. On a small, fast model the post-processing stops being
free, and any deployment budget that lists only the model's forward time is
under-reporting by that much.

**4. The detector now beats the classical pipeline — on 4 or more threads.** 1.20 ms
vs 2.13 ms end to end, with mAP 0.91 vs 0.53. Step 3 recorded the eager model as
slower than the baseline and step 5 was set up to find out whether that was the
architecture or the engine. It was the engine, on a full thread budget, and the
architecture, on a single thread. Both halves of that sentence are the result.

**5. The first measurement was thrown away, and why is the most reusable finding
here.** Step 5 first ran unattended at 14:06 on 2026-09-05, immediately after the
96-minute ablation, and recorded ORT-8t **1.225 ms** and eager-8t **3.773 ms** (kept as `runs/onnx_after_ablation.json`). Same
weights, same code, same box, re-run idle the next morning: **1.014** and **2.750** —
17% and 27% faster. The classical baseline was not timed in the discarded run; against step 2b it was 5% slower (2.02 → 2.13 ms).

(Corrected 2026-12-24, four statements on this page checked against the run files: the AP harness has 29 paper-derived cases, not 15; the discarded run was 21 % and 37 % slower than the idle one, which is the same pair as "17 % and 27 % faster" read the other way; photometric augmentation recovers about half of the gap, 0.375 of 0.727 mAP, not a third; and the discarded run's file is kept in `runs/`.)

WSL exposes no temperature sensor, so the cause cannot be read directly. But the
box had just finished 1.6 hours (96 min) at sustained 8-thread load, and every row of the network was slower: 21 and 37 %
on 8 threads, 58 and 82 % on 4, 32 and 23 % on one (ONNX Runtime and eager). That fits a power or heat limit but does not
prove one. (Corrected 2026-12-28: this said the single-threaded number
barely moved, and above that the classical baseline moved 5% "in the same comparison".)
Three consequences, adopted for the rest of the track:

- a latency number is only reported with the conditions it was taken under
  (load, other processes, what ran on the box in the previous hour);
- nothing timed directly after a training run is trusted;
- both measurements stay in the repo — `runs/onnx_after_ablation.json` is the
  unattended run, `runs/onnx.json` is the idle re-run — because a number that was
  silently replaced is worse than a number that was wrong.

The 3.87 ms in step 3's table was taken in-process after 37 minutes of training and
has the same problem; its footnote points here.

### Step 6 — Edge-AI: INT8 and pruning

**Status: measured 2026-09-23 on the full `hard/val` split (2000 images), box idle, load average 0.28 at start.** The smoke run that preceded it is described at the end of this section and is not quoted.

Step 5 ended with the detector at 3.69 ms on one thread against the classical
pipeline's 2.13 ms — slower on the core budget a ROS 2 node is most likely to
be given. Step 6 asks whether that can be fixed without touching the
architecture, using the two tools that actually shrink CPU latency: fewer bits
per multiply, and fewer multiplies.

#### 6a — static INT8 through ONNX Runtime (`quantize.py`)

Static, not dynamic, because this is a convolutional network. Dynamic
quantization stores INT8 weights and computes each activation's scale at run
time from its observed range, so every convolution pays for a range pass and a
quantize step before it runs. Static quantization fixes the activation scales
once, from a calibration pass, and the runtime executes the whole conv chain in
INT8 with fused requantization. Both are measured; the dynamic row is there to
show the gap, and the gap came out smaller on one thread than the paragraph
above expected (the table says how much).

The graph is written in QDQ form (standard `QuantizeLinear` /
`DequantizeLinear` nodes, fused by ONNX Runtime into `QLinearConv` at session
load) rather than QOperator, which writes runtime-specific fused ops into the
file. Activations are unsigned and weights signed per channel — the U8S8
pairing the x86 INT8 kernels want, and per-channel weight scales are the
single largest accuracy lever in post-training quantization. The fp32 graph is
first run through `quant_pre_process` (shape inference + optimisation) so the
quantizer sees fused Conv/BN pairs and known shapes.

**Calibration images come from the training split, never from val.** Val is
what the INT8 graph is scored on; calibrating on it would make the drop look
smaller than it is on new frames. Three calibration methods are compared —
MinMax, Percentile (99.99) and Entropy — on the same 200 training images.

Verification is end to end, as in step 5: the INT8 graph goes through the same
`onnx_predict` and the same `ap.py` as the fp32 graph, on the same images. The
numbers that matter are the mAP drop, the per-class drop, and the **recall on
objects under 50% visible** — the small, low-contrast detections quantization
noise takes first, and the ones the classical pipeline could never find.

`nice -n 10 python quantize.py --calib 200` → `runs/quant_{minmax,percentile,entropy,dynamic}.json`

Reproduced 2026-11-22 (`quantize.py --methods minmax --tag _ort123`, then `_ort130`, one per
ONNX Runtime version): under ORT 1.23.2 the INT8 file is bit-identical to the tracked
`runs/detector_int8_minmax.onnx` (SHA-256 b63c2f017eee…); under ORT 1.30.0 the bytes
differ (aa7f0541a3d8…) but the score does not (mAP 0.909709, 10,849
detections, as tracked). To reproduce the file, pin the runtime; the score survives the upgrade.

| graph | mAP | Δ mAP | ms 1 thread | ms 4 threads | MB | recall vis<0.5 |
|---|---|---|---|---|---|---|
| fp32 ORT (same pre-processed graph) | 0.9107 | — | 3.57 | 1.52 | 1.53 | 0.910 |
| INT8 static, MinMax | 0.9097 | -0.0010 | 1.38 | 0.61 | 0.42 | 0.910 |
| INT8 static, Percentile 99.99 | 0.9060 | -0.0048 | 1.38 | 0.62 | 0.42 | 0.910 |
| INT8 static, Entropy | 0.9097 | -0.0010 | 1.35 | 0.60 | 0.42 | 0.910 |
| INT8 dynamic (activation ranges set at run time) | 0.9097 | -0.0010 | 1.82 | 1.54 | 0.41 | 0.898 |

Model time only; add step 5's 0.18 ms decode to every row for end to end.

Two rows there are the same file. `detector_int8_minmax.onnx` and
`detector_int8_entropy.onnx` have the same SHA-256, so the MinMax and Entropy
rows are one graph scored twice and timed twice, and the 1.38 against 1.35 ms is
the run-to-run spread, not a difference between calibration methods. The
histograms were built (Entropy took 6.5 s against MinMax's 1.7 s); the KL search
simply chose the full range on every one of the 21 quantized activations, which
is what happens when the activations are bounded and not heavy-tailed. Only
Percentile produced a different graph.

How repeatable is a latency row: the same INT8 file, timed in three fresh
processes later the same night on the same box (those runs are not tracked in `runs/`), gave 1.36, 1.44 and 1.80 ms,
while the fp32 graph gave 3.72, 3.96 and 4.51 ms in the same three runs. The
ratio held at 2.5 to 2.75x. Every number in the table is one sample of 200
images taken in one quiet window, so treat the ratio as the result and ignore
differences under about 10% between rows.

#### 6b — structured channel pruning (`prune.py`)

Structured, not unstructured, because the target is latency. Zeroing half the
individual weights leaves every convolution the same shape and the same cost —
a dense kernel does not skip zeros. Removing whole output channels makes the
next layer's input narrower too, and the multiply-accumulates go down in the
shape of the network rather than on paper.

Channels are ranked by the BatchNorm scale γ of their conv+BN block (network
slimming): a channel whose γ is near zero is one the network has already
learned to ignore. A global threshold across all blocks lets the layers the
network uses least lose the most.

**Masks are not pruning.** A masked model proves an accuracy claim and not a
latency claim, so the surgery is explicit: a physically narrower network is
built, the surviving weights are copied in, and every consumer of a pruned
tensor has its input channels sliced to match. The FPN makes that non-trivial
— `c2[1]` feeds both `c3[0]` and the lateral `l2`, `c3[1]` feeds `c4[0]` and
`l3`, `c4[1]` feeds `p4`, `s2` feeds all three heads — and the wiring is
spelt out in the file. `s3` is left unpruned because its output is summed
with `l2(x2)`, whose channels have no γ of their own. With ratio 0 the pruned
network reproduces the original to 1e-5 (`test_edge.py`), which is the check
that catches a wrong channel index: that bug does not crash, it trains to a
low loss with the wrong channels wired together.

After pruning, a short fine-tune with the same dataset class and the same
losses as step 3 (imported, not duplicated), then export through the same
`export` and the same timing harness. `--int8` quantizes the pruned graph too.

`nice -n 10 python prune.py --ratios 0.25 0.5 --finetune-epochs 3 --int8` → `runs/prune_{25,50}.json`

| graph | params | MACs | mAP before fine-tune | mAP after | ms 1 thread | MB |
|---|---|---|---|---|---|---|
| full (step 3) | 380,631 | 215.0 M | 0.9107 | — | 3.69 | 1.53 |
| pruned 25%, global | 252,978 | 155.6 M | 0.2199 | 0.8919 | 2.84 | 1.02 |
| pruned 50%, global | 144,427 | 101.8 M | 0.0000 | 0.8454 | 2.42 | 0.58 |
| pruned 25% + INT8 | 252,978 | 155.6 M | — | 0.8899 | 1.41 | 0.29 |
| pruned 50% + INT8 | 144,427 | 101.8 M | — | 0.8411 | 1.25 | 0.18 |

The 215.0 M MACs and 380,631 parameters are counted, not estimated
(`count_macs`, convolutions only, checked against a hand count in
`test_edge.py`).

#### 6c — the curve (`edge_curve.py`)

One figure, `out/edge_curve.png`: model latency at **one thread** on the x
axis, mAP on the y axis, every graph above a labelled point, the classical
pipeline's 2.13 ms as a dashed line. One thread because that is the setting
step 5 left unresolved and the only one that does not depend on how many
cores the box was given.

![mAP against one-thread latency for every graph](../out/edge_curve.png)

#### What the numbers showed

1. **Static INT8 turns the one-thread loss into a win and takes nothing
   measurable with it.** 3.57 → 1.38 ms (MinMax) / 1.35 ms (Entropy) on one
   thread (the same file timed twice, see above), 2.6×, under the classical
   2.13 ms; 1.52 → 0.61 / 0.60 ms on four. mAP
   0.9107 → 0.9097, every class within 0.0015, recall on objects under half
   visible unchanged at 0.910 on the same 53 objects.
2. **Two calibration methods produce the same graph and the elaborate one
   loses.** MinMax and Entropy do not merely agree to four decimals, they hash
   the same: on this network the entropy search keeps the full range on every
   quantized activation. Percentile 99.99 costs 0.0048, five times
   the others, almost all on the box class (0.914 → 0.904): with 200 images the
   percentile clip picked a range too tight for something box depends on.
3. **Dynamic quantization was expected to buy no speed; on one thread it bought
   half.** 3.57 → 1.82 ms at one thread but 1.54 against 1.52 at four. The
   integer conv kernels did the single-thread work faster and did not scale; the
   static QDQ graph did both. The expectation in the 6a paragraph above was wrong
   on one thread and stays there next to the measurement.
4. **Pruning is the wrong tool for this network.** 25 % of channels = 28 % of
   MACs = 20 % of latency (2.84 ms) for −0.019 mAP after three epochs; 50 % =
   53 % of MACs = 32 % of latency (2.42 ms) for −0.065. Latency falls slower
   than arithmetic because the narrow convolutions run the kernels less
   efficiently. Profiled on one thread (`edge/profile_ops.py` → `runs/op_profile.json`),
   time outside the kernels is 0.04 ms, ONNX Runtime pads the pruned channel
   counts (+5 % executed MACs) and the convolutions run 17 % slower per
   MAC; per-operator overhead is not the cause. Before fine-tuning the pruned
   networks scored 0.220 and 0.000: the γ ranking was never trained toward
   sparsity, so what it removed was in use. Pruned 50 % + INT8 reaches 1.25 ms,
   under 10 % faster than static INT8 alone, for seven points of mAP. Decision:
   static INT8, no pruning. A smaller network is a training decision.

#### What the smoke run showed, and what it does not prove

`quantize.py --calib 32 --n-eval 100` and `prune.py --ratios 0.25
--finetune-epochs 0 --n-eval 100`, on the first 100 val images, box not
idle, thread count 2. Recorded here only as evidence the pipeline runs; none
of it is a result. Static INT8 executed at roughly a third of the fp32
single-thread time with a mAP change in the third decimal on that subset;
Percentile calibration cost more than MinMax or Entropy on 32 images; 25%
global pruning without fine-tuning collapsed mAP, as it should — the γ ranking
was never trained toward sparsity, and fine-tuning is the step that decides
whether pruning is worth anything here. The smoke outputs were deleted and
`runs/*_smoke*` is gitignored so a subset number can never be mistaken for
the table.

#### What the numbers will and will not prove

- A 1-thread x86 latency under ONNX Runtime is **not** a Jetson latency. The
  deployment target is an ARM core plus TensorRT, a different INT8 path on
  different hardware. The *ordering* of the graphs is expected to carry; the
  ratios are not. No Jetson is available to this project and the claim stays
  "one x86 thread".
- mAP on `hard/val` is a claim about this simulator's appearance
  randomisation, as in every step before it.
- Post-training quantization only. If the INT8 drop on the full set is above
  ~0.01, quantization-aware training is the next step, not a different
  calibration method.



### Step 7 — real photos (HOPE), measured 2026-11-21

The sim-to-real question asked on real images for the first time. `eval_real_hope.py`
runs both detectors on the 50 labelled validation photos of HOPE-Image (Tyree et al.,
IROS 2022, [arXiv 2203.05701](https://arxiv.org/abs/2203.05701); BOP copy at
huggingface.co/datasets/bop-benchmark/hope, CC-BY-SA-4.0, images not in this repo):
28 toy groceries in 10 real scenes, RealSense D415, 1920 × 1080. Cans count as
`cylinder`, cardboard boxes as `box` (by product type from the object names, an
assumption); bottles, cartons and the yogurt cup are ignored, as are objects under
10 % visible. Same crop rule as `prep_real.py`; the 45° square (1,150 px) is taller than
the frame, so the crop is the full 1,080 px (42.5°). Objects come out at a median
27.9 px at 192 px, the sim's own size (28.4 px), so scale is not the gap.

| model (sim training regime) | mAP@[.5:.95] | AP50 | AP box | AP cylinder | recall@0.5 box / cyl |
|---|---|---|---|---|---|
| `easy` (fixed appearance) | 0.0002 | 0.0018 | 0.0001 | 0.0003 | 0.018 / 0.023 |
| `hard` (randomised hue, table, light) | 0.0063 | 0.0218 | 0.0126 | 0.0000 | 0.131 / 0.000 |

275 boxes and 310 cans scored, 16.9 objects per image counting ignored ones (sim: 3–6).
The harness is not the cause: `python test_real_hope.py <hope/val>` feeds these labels back
as detections and gets mAP 1.0 (also with extra detections on every ignored object).
The table keeps the sim's top 10 detections per image, which caps recall at 0.846 here
(45 of 50 photos have more than 10 scored objects). With the top 100 (`--k 100`,
`runs/real_hope_k100.json`) `hard` reaches mAP 0.0068, recall@0.5 0.204 box / 0.019 cylinder:
the cap is not the gap.
Nor is the class label: scored class-agnostic (a detection counts on any can or box,
whatever its label), `hard` gets mAP 0.0084 (0.0063 per class) and recall@0.5 0.089.
The detector misses the objects; it does not find them and name them wrong.
Recall alone overstates it: the same boxes scored on a photo of another scene still reach
recall@0.5 0.048 (top 10) and 0.108 (top 100), about half of the real values. Ranked by score it
looks better, class-agnostic mAP 0.0084 against 0.0007 by chance, but the 50 photos come from
10 scenes: resampling whole scenes puts the difference between -0.0002 and 0.0183 (95 %), so
even that is not shown to beat chance.
The edge graphs behave the same on the photos (`--ckpt runs/detector.onnx
runs/detector_int8_minmax.onnx runs/detector_int8_dynamic.onnx`, 1 thread,
`runs/real_hope_onnx.json`): fp32 ONNX reproduces every field of the PyTorch row
(mAP 0.0063), static INT8 (calibrated on sim images only) gives 0.0061 and dynamic INT8 0.0059.
INT8 moves real-photo mAP by at most 0.0004, far inside the scene-resampling spread above;
quantisation neither causes nor fixes the failure.
**Negative result: neither model transfers.** Randomisation helps (mAP 0.0002 → 0.0063,
roughly 30×, box recall 2% → 13%) but from almost nothing to almost nothing. (Corrected
2026-12-24: this said 31×. The run file keeps four decimals, so the ratio is only known
to lie between 25× and 42×.) Diagnostics, not in the table:
class-agnostic recall@0.5 is 0.089 for `hard`, so localisation fails too, not only the
class; keeping 100 peaks instead of 10 changes mAP by under 0.001 (`runs/real_hope_k100.json`),
so the per-image cap is not the cause; above score 0.3 the `hard` model calls 353 of 398 detections `box`,
cans included. The photos have printed labels, objects piled in a bag and a sofa behind
them; the randomiser varies only hue, table and light of flat-coloured primitives.
Which of those differences costs most is measured below: hardly the background, partly the printed texture; the rest (piles, shapes) is not separated. The lever: textured objects and distractors in the
sim, then re-measure here. Checked before any training
(`render_detail.py`, `runs/render_detail.json`, 48 renders each, 3 s): the texture regime as
coded does not carry the photos' fine detail. Median Laplacian variance is 98.6 for `tex` and
165.5 for `texd` against 1461.5 on the photos (`hard` 90.6), and their saturation overshoots
(156.8 against 86.2). The existing photometric augmentation (pixel noise) reaches 306.8, so
it is the cheaper first arm.
Split by region (`obj_bg`: inside the object boxes against outside them), the photos give
2587.4 / 461.5 and the `hard` sim set 744.1 / 10.7: the background gap
(43×) dwarfs the object gap (3.5×), because the sim table is nearly flat. `texd`'s
distractors lift the background to 92.7, `tex` leaves it at 21.2. The object number includes
outlines, not only texture: the fixed-look `easy` set reaches 4133.9 inside its boxes on edges alone.
Texture, not noise, carries most of it: Immerkær's estimator (CVIU 1996) puts the photos' white-noise
σ at 3.57 grey levels at most (sim 0.39), and white noise that size adds at most 20σ² = 255 to the
Laplacian variance of 1461.5. The photometric augmentation already matches that noise (σ 3.53) and
still stops at 306.8: matching the noise does not reach the texture.
The background is the bigger difference, but not what defeats the model. As a diagnostic that uses
the labels (not a fix), everything outside the labelled boxes is replaced: with the sim's mean grey,
`hard` reaches mAP 0.0080 (class-agnostic 0.0140) and 0.393 of its confident boxes
hit an object; blurred, 0.0057 and 0.232; as taken, 0.0063 and 0.264. With no background
at all the model still misses the objects, so the failure is on the objects themselves: the next
randomisation has to change how the objects look, not only what surrounds them.
Which part of the objects: on the same grey, each labelled box filled with the photo's mean colour
inside it (printed labels gone, every object a flat rectangle) lifts class-agnostic mAP from 0.0140
to 0.0702 and confident boxes on an object from 0.393 to 0.640. The printed texture is one measured cause of the failure. It is not all of it: flat rectangles in a pile still score far below the sim's own
0.9099, so the piles and shapes matter too (cans become rectangles here, so only the
class-agnostic numbers are fair).
A regime for that, built and checked before any training: `texl` (`gen_dataset.label_images`) puts
printed-label-like textures on the objects (high-contrast bands, blocks and thick text; a first try
with fine 128-texel print barely moved the number, scratch only). Detail inside the object boxes rises to 1894.6 against
671.3 for `tex` and 2587.4 on the photos (`render_detail.py`). A model trained on it
is measured below, under the plan written before that training.
The textures alone reproduce the failure inside the sim (`texture_shift.py`, `runs/texture_shift.json`,
300 fresh renders each, inference only): the `hard` model scores class-agnostic mAP 0.9108 on
`hard` renders (the first 300 val images, pixel for pixel), 0.1047 on `tex` and 0.0720 on `texl`. A model
that never saw textures collapses on them in the sim too, most of the way down to the photos'
0.0084, so `texl` is a sim test bed for the failure that needs no real images.
Corrected 2026-12-24: this paragraph blamed the objects, but both regimes also texture the table. On regime `table` (the
`texl` scenes with plain-colour objects, `runs/texture_shift_table.json`, 300 renders) the `hard` model already
falls to 0.2416. In the sim the textured table alone does most of the damage, and the object labels take the score from there
to 0.0720. The photos behave differently: greying out their background barely helped (above).

Global image statistics are not it either (`gap_real_hope.py`, `runs/real_hope_gap.json`,
1 thread, 9 s). The real crops carry far more fine detail (texture or noise; the measure
does not separate them), median Laplacian variance 1461.5 against
83.8 for the `hard` sim set, and more saturated (86.2 against 34.9). Moving the photos
toward the sim at test time, calibrated on image statistics only (no labels, no mAP):

| `hard` on the real photos | mAP@[.5:.95] | class-agnostic mAP | recall@0.5 box / cyl |
|---|---|---|---|
| as taken | 0.0063 | 0.0084 | 0.131 / 0.000 |
| colour matched (per-channel mean/std of the sim set) | 0.0036 | 0.0040 | 0.105 / 0.010 |
| blurred (σ 1.0 px, Laplacian variance 84.1) | 0.0073 | 0.0108 | 0.131 / 0.003 |
| blurred, then colour matched | 0.0067 | 0.0085 | 0.109 / 0.003 |

Colour matching hurts; blur moves mAP by 0.0010, smaller than the scene-level spread above.
Removing the fine detail the sim never had does not make the objects findable, so the gap is in
the objects' appearance and the clutter, not in a global colour or sharpness shift a
pre-processing step could undo.

It is not silent on the photos either. Its top score per photo has median 0.813 (0.990 on the
sim set), it keeps 7.96 detections above 0.3 per photo (4.53 in sim) at a median side of
26.7 px, the objects' own size, and 0.264 of those sit on a labelled or ignored object at
IoU ≥ 0.5, against 0.078 for the same boxes on a photo of another scene (difference
0.073 to 0.308 by scene bootstrap, 95 %). Above chance, but three of four confident boxes
match no object at IoU 0.5: confident, right-sized, and mostly in the wrong place.

**Where the `box` calls land** (`confusion_real_hope.py`, `runs/real_hope_confusion.json`, measured 2026-12-23,
inference only, 27 s). Each detection above 0.3 is matched class-agnostically at IoU 0.5 to the object it sits on:

| `hard` model, 398 detections above 0.3 | called `box` | `cylinder` | `sphere` |
|---|---|---|---|
| on a box (275 scored) | 34 | 0 | 0 |
| on a can (310 scored) | 9 | 0 | 0 |
| on an ignored object | 46 | 9 | 1 |
| on nothing | 264 | 5 | 30 |

The collapse is mostly not cans given the wrong name: 264 of the 353 `box` calls sit on no object, and a
confident detection finds only 9 of the 310 cans (all 9 called `box`, none `cylinder`). Cylinder recall is 0
because the cans are not localised, and the few that are get the wrong class.
The preference is not in the sim. The same model on `hard/val` names 8,937 of 8,950 matched objects correctly
and its 32 unmatched detections split 10 / 14 / 8. It appears under a shift, also one with no photo in it:
the `easy` model on `hard/val` (fixed look against randomised hue, table and light) calls 513 of the 1,192
cylinders it finds and 186 of the 872 spheres `box`, names only 26 of 1,413 found boxes anything else, and 412 of its
681 unmatched detections are `box`. `box` is the class this detector falls back to when the appearance is unfamiliar.
Why that class is not measured. One reading, untested: a box is the only primitive with straight edges and
corners inside its outline (faces at different brightness), and printed labels, text and clutter put that
evidence everywhere; flattening the print (masking rows above) lifts confident boxes on an object from 0.393 to 0.640,
which fits but does not isolate it. The test is the same table for a model trained on `texl`.

**Plan for the `texl` training run, written 2026-12-23 before the training.**

- Trained: one model, `det_texl_none`. Everything but the training images is as for `det_hard_none`: 12,000
  rendered images (10,500 fit, 1,500 tune), 25 epochs, batch 32, peak learning rate 2.5e-3, width 32, no
  augmentation, seed 0. The epoch count is fixed; the final epoch is the model.
- Measured on the 50 HOPE photos, once: `eval_real_hope.py`, top 10 detections per image, 500 scene draws.
- Rule: "transfers better" is written only if both 95 % intervals lie above 0: (1) class-agnostic mAP of the
  `texl` model minus its chance control, by scene bootstrap, and (2) class-agnostic mAP of the `texl` model minus
  that of the `hard` model, with both models scored on the same scene draws (`--paired`). Anything else is
  written as "no shown improvement".
- Also reported, outside the rule: mAP on `hard/val` (the cost on plain objects), 300 `tex` and 300 `texl` renders
  (`texture_shift.py`), and confident detections by class and on no object (`confusion_real_hope.py`).
- No second arm and no tuning on the photos. Any later run on them is exploratory.
- Known limits: one training seed; the 24 label textures are one fixed bank, so the `texl` renders test new
  scenes, not new labels; the diagnosis that led here used the same 50 photos.

**Result of the `texl` run, measured 2026-12-24.** By the rule above, the `texl` model transfers better: both
intervals lie above 0. It is still not a usable detector on the photos.

| on the 50 photos, top 10 per image | `hard` | `texl` |
|---|---|---|
| mAP@[.5:.95], per class | 0.0063 | 0.0151 |
| class-agnostic mAP | 0.0084 | 0.0427 |
| minus chance, 95 % by scene (rule 1) | -0.0002 to 0.0183 | 0.0203 to 0.0674 |
| `texl` minus `hard`, same draws, 95 % (rule 2) | | +0.0343 (0.0147 to 0.0611) |
| class-agnostic recall@0.5 (chance) | 0.089 (0.048) | 0.255 (0.036) |
| recall@0.5 box / cylinder | 0.131 / 0.000 | 0.182 / 0.058 |

Where its 278 detections above 0.3 land (`runs/real_hope_confusion_texl.json`), same matching as the table above:

| `texl` model, 278 detections above 0.3 | called `box` | `cylinder` | `sphere` |
|---|---|---|---|
| on a box, `texl` model | 33 | 4 | 0 |
| on a can, `texl` model | 40 | 10 | 7 |
| on an ignored object, `texl` model | 27 | 16 | 2 |
| on nothing, `texl` model | 78 | 18 | 43 |

`box` calls on no object fall from 264 to 78, and confident detections find 57 of the 310 cans instead of 9.
The gain is in finding cans, not in naming them: 40 of those 57 are called `box`, and confident hits on boxes
stay flat (34 before, 37 now). Half of the confident detections (139 of 278) still sit on nothing.

| in the sim, class-agnostic mAP | `hard` | `texl` |
|---|---|---|
| 300 `hard` renders | 0.9108 | 0.8737 |
| 300 `tex` renders | 0.1047 | 0.8102 |
| 300 `texl` renders | 0.0720 | 0.8698 |

The cost on plain objects: per-class mAP on all 2,000 `hard/val` images falls from 0.9107 to 0.8765. The score on
`tex`, whose object textures the model never saw, says it did not only memorise the 24 labels.
Closing the texture gap in the sim (0.0720 to 0.8698) moves the photos only from 0.0084 to 0.0427, so most
of the real gap is something else; piles, real shapes and camera pose are not separated here.

What this does not show: one training seed, so the interval covers the choice of photo scenes, not training
luck. `texl` changes two things at once, printed labels on the objects and procedural textures on the table; a
model trained with a textured table and plain-colour objects separates them (regime `table`, plan and result below). The photos were already used for the diagnosis
that picked this texture. Training ran on 4 threads beside other jobs with two 10-minute pauses, so the img/s in
`runs/log_texl_none.txt` and the latency in `runs/det_texl_none.json` are not performance numbers.

```bash
python gen_dataset.py --regime texl --n 12000
python train_det.py --regime texl --epochs 25 --no-cross --state runs/state_texl.pt \
    --save runs/det_texl_none.json --ckpt runs/det_texl_none.pt
python eval_real_hope.py --root <hope/val> --ckpt runs/det_hard_none.pt runs/det_texl_none.pt --paired --out runs/real_hope_texl.json
python confusion_real_hope.py --root <hope/val> --ckpt runs/det_texl_none.pt --out runs/real_hope_confusion_texl.json
python texture_shift.py --ckpt runs/det_texl_none.pt --full-val --out runs/texture_shift_texl.json
```

**Plan for the control, regime `table`, written 2026-12-24 before any training. Trained 2026-12-27, result below.**

`texl` changed the objects and the table together. Regime `table` is `texl` with plain-colour objects: same scenes,
sizes, poses, lights, table textures, labels and random stream; only object pixels differ (`test_table_regime.py`).

- Train: one model, `det_table_none`, settings exactly as `det_texl_none` (12,000 images, 25 epochs, batch 32, 2.5e-3,
  width 32, no augmentation, seed 0), final epoch.
- Measure once on the 50 photos, top 10, 500 scene draws: class-agnostic mAP, `texl` minus `table` and `table` minus
  `hard`, each paired on the same draws. In the sim: `hard/val`, and 300 renders each of `hard`, `table`, `texl`.
- **Exploratory.** These 50 photos have already chosen the texture and judged the `texl` model. A result here is a
  lead to check on other photos, not a confirmed cause.

| 95 % interval on the photos | what will be written |
|---|---|
| `texl` minus `table` above 0 | with this seed, object textures add something beyond the table textures |
| `texl` minus `table` contains 0 | not separated; this is not evidence that the table did it |
| `texl` minus `table` below 0 | the object textures hurt; the table textures alone do better |
| `table` minus `hard` above 0 | table textures help even with plain-colour objects |

What the interval can detect: the `texl` minus `hard` interval, 0.0147 to 0.0611, is 0.0464 wide, a standard error of
about 0.012. If `texl` minus `table` is as noisy, its interval clears 0 only for an observed difference of about 0.023 or more, and a
true difference must be near 0.033 to be found four times in five. The whole gain was 0.0343. So the control is likely
to answer only if the table gave almost none of the gain; if the two share it, expect "not separated".

**Pass rule, added 2026-12-27, still before the training and before any image of the `table` training set exists.** The
control passes if it separates the two causes: the 95 % interval of `texl` minus `table` (both seed 0, same draws)
excludes 0. If it contains 0, the control failed to separate them and is published as failed, whatever `table` minus
`hard` shows. One training run, final epoch, one scoring. The second `texl` seed does not enter the rule.

**Which run first: a second `texl` seed, then this control.** One run is about 67 minutes of compute: the `texl` run took 5,218 s by the clock (87 min), with epochs 12 and 24 at 14 img/s against 50–81 img/s for the other 23, and at the pace of those 23 it is about 4,040 s. (Corrected 2026-12-24: this said about 64 minutes, 3,840 s for `texl`; neither number is in `runs/det_texl_none.json` or `runs/log_texl_none.txt`. The log does not say why the two epochs were slow.)

- The interval covers the choice of photos, not training luck, and nobody has measured the spread between seeds on the
  photos. The control compares two single runs, so a seed effect of 0.02 would look like an answer about textures.
- The second seed tests the result already published, and it gives the first measure of that spread, without which the
  control cannot be read.
- Rule for the seed run (`--seed 1`, same images): the gain is written as repeated only if `texl` seed 1 minus `hard`
  has a 95 % interval above 0 on the same draws; otherwise the text says it did not repeat. The difference between the two `texl` seeds is reported
  either way. Two seeds give a rough size, not a distribution, and `hard` still has one.

**Result of the seed run, measured 2026-12-26.** By the rule above the gain is repeated: `texl` seed 1 minus `hard` is
+0.0380 (0.0187 to 0.0594 at 95 %) on the same scene draws. Same images and settings as seed 0, all 25 epochs, scored once.

| on the 50 photos, top 10 per image | `hard` | `texl` seed 0 | `texl` seed 1 |
|---|---|---|---|
| mAP@[.5:.95], per class, by seed | 0.0063 | 0.0151 | 0.0174 |
| class-agnostic mAP, by seed | 0.0084 | 0.0427 | 0.0464 |
| minus `hard`, same draws, 95 % by scene | | +0.0343 (0.0147 to 0.0611) | +0.0380 (0.0187 to 0.0594) |
| recall@0.5 box / cylinder, by seed | 0.131 / 0.000 | 0.182 / 0.058 | 0.189 / 0.058 |
| mAP on its own sim val images (`texl/val`) | | 0.8676 | 0.8631 |

- The two seeds differ by 0.0037 in class-agnostic mAP (0.0427 and 0.0464). Each was scored in its own run against `hard`; the two
  were not paired with each other, so this is a difference of two table cells, not an interval.
- Still not a usable detector: 0.0464 on the photos against 0.8626 class-agnostic on its own sim val images.
- Not shown by this run: which part of `texl` does it. That is the control's question, answered below for seed 0. Two `texl` seeds and one `hard` seed; the same 50 photos that
  chose the texture. The confusion table and `texture_shift.py` were not rerun for seed 1.

```bash
python train_det.py --regime texl --epochs 25 --no-cross --seed 1 --state runs/state_texl_s1.pt \
    --save runs/det_texl_s1.json --ckpt runs/det_texl_s1.pt
python eval_real_hope.py --root <hope/val> --ckpt runs/det_hard_none.pt runs/det_texl_s1.pt --paired --out runs/real_hope_texl_s1.json
```

```bash
python gen_dataset.py --regime table --n 12000
python train_det.py --regime table --epochs 25 --no-cross --state runs/state_table.pt \
    --save runs/det_table_none.json --ckpt runs/det_table_none.pt
python eval_real_hope.py --root <hope/val> --ckpt runs/det_table_none.pt runs/det_texl_none.pt --paired --out runs/real_hope_table.json
python eval_real_hope.py --root <hope/val> --ckpt runs/det_hard_none.pt runs/det_table_none.pt --paired --out runs/real_hope_table_hard.json
```

**Result of the control, measured 2026-12-28. It passed its rule: the object textures add something beyond the table
textures, with this seed.** Trained once, all 25 epochs, scored once.

| on the 50 photos, top 10 per image, seed 0 | `hard` | `table` | `texl` |
|---|---|---|---|
| objects / table in training | plain / plain | plain / textured | labels / textured |
| mAP@[.5:.95], per class, control | 0.0063 | 0.0041 | 0.0151 |
| class-agnostic mAP, control | 0.0084 | 0.0112 | 0.0427 |
| recall@0.5 box / cylinder, control | 0.131 / 0.000 | 0.080 / 0.039 | 0.182 / 0.058 |

- `texl` minus `table`: +0.0315 (0.0139 to 0.0514 at 95 %, same scene draws). The interval excludes 0, which is the pass rule.
- `table` minus `hard`: +0.0028 (-0.0096 to 0.0164). It contains 0: textures on the table alone show no gain. That is not
  proof of no effect, because a gain as small as this one could not be seen here.
- In the sim the same split shows. The `table` model scores 0.8957 on `hard` renders and 0.8945 on `table` renders, but 0.4576
  on `texl` renders, where the objects carry labels it never saw (`runs/texture_shift_table_table.json`, class-agnostic).
- Limits: one training seed per regime in this comparison, and the interval covers the choice of photos, not training luck. These photos
  chose the texture, so this stays a lead to check on other photos. No model was trained with labels on a plain table, so it is
  not shown that the object textures work without the table textures. 0.0427 is still not a usable detector.
- The training was stopped and resumed from its state file (laptop on battery) and shared the machine with other jobs, so
  the times in `runs/det_table_none.json` are not performance numbers.

```bash
python texture_shift.py --ckpt runs/det_table_none.pt --regimes hard table texl --full-val --out runs/texture_shift_table_table.json
```

Measured before this training, inference only, class-agnostic mAP on 300 renders each (`texture_shift.py --regimes hard table texl`,
`runs/texture_shift_table.json`, `runs/texture_shift_table_texl.json`):

| renders | objects | table | `hard` model | `texl` model |
|---|---|---|---|---|
| `hard` | plain | plain | 0.9108 | 0.8737 |
| `table` | plain | textured | 0.2416 | 0.8778 |
| `texl` | labels | textured | 0.0720 | 0.8698 |

### From box to table position, measured 2026-12-23

The detector stops at boxes in pixels. `table_position.py` takes one more step: the camera pose is known, so the
centre of a box is a ray, and the ray meets a horizontal plane at one point. The plane height is the one fitted
number, 27 mm, the height with the lowest median error for the labelled boxes of 2,000 training images. All of
`hard/val`, detections above 0.3, matched to the same class at IoU 0.5 (`runs/table_position.json`, 28 s, 2 threads):

| object visible | found | median error, mm | p95, mm |
|---|---|---|---|
| ≥ 98 % | 7,401 | 5.03 | 14.94 |
| 70–98 % | 1,357 | 6.6 | 20.99 |
| 10–70 % | 183 | 9.85 | 38.07 |

Over the 8,941 of 8,992 objects it finds, the median is 5.27 mm and the p95 16.68 mm. The labelled boxes give 5.29 mm: the
detector adds nothing, the step from box to position is the limit. Two causes, both geometric. The centre of a box
is not the projected centre of the object, and one plane height stands for objects 40 to 80 mm tall. And when the
lower part of an object is hidden, the box covers only the visible upper part, its centre moves up in the image,
and a higher pixel is a farther point on the table. The next lever is a head that predicts the object's own centre
or its contact point, not a better box.

`export_walkthrough.py` writes every stage for three validation pictures to `runs/walkthrough.json`. Each scene is
stored twice: as it is in `hard/val`, and rebuilt object for object under the same light with the textures of `tex`
(the script stops if the rebuilt plain picture is not equal in every pixel). Only the paint differs:

| `hard/val` picture | plain: found, false peaks | painted: found, false peaks |
|---|---|---|
| 197 | 6 of 6, 0 | 4 of 6, 11 |
| 491 | 6 of 6, 0 | 3 of 6, 4 |
| 1178 | 6 of 6, 0 | 2 of 6, 6 |

Three pictures are an illustration; the measured drop over 300 is in step 7 (`runs/texture_shift.json`).

## Block 2 — closed

What was measured, in one paragraph. On a tilted-camera tabletop with exact
segmentation-buffer labels, a hand-written COCO AP harness (29 paper-derived cases,
end-to-end controls) scored a fully fitted classical pipeline at **mAP 0.532** and a
381k-parameter anchor-free heatmap detector at **0.911**, with the per-class spread
collapsing from 0.30 to 0.006 and the classical occlusion cliff absent. Training
on randomised appearance is what transfers: an un-randomised model collapses to
**0.15** under appearance shift, photometric augmentation recovers it only to 0.52,
and on top of the randomiser it adds **0.0007**. Through ONNX Runtime the detector
runs at **1.20 ms** end to end on 8 threads against the classical 2.13 ms, identical
mAP, and the first latency measurement was discarded for having been taken on a
hot box. Step 6, measured 2026-09-23: static INT8 through ONNX Runtime brings the
one-thread model time from 3.57 ms to **1.38 ms** at −0.0010 mAP, under the
classical 2.13 ms; structured channel pruning costs 0.019 to 0.065 mAP for 20 to
32 % less latency and is not the tool for this network.

What carries into project 3 (RL on a biped in MuJoCo): the domain-randomisation
asymmetry in step 4 finding 5 is the design rule for the physics randomiser; the
"measure on an idle box, record the conditions" rule in step 5 finding 5 applies
to every steps-per-second figure; and the heatmap head's lineage from block 1's
soft-argmax is the keypoint front end a visuomotor policy would use if the duck
ever gets a camera policy.

### Viewing the scene

`out/showcase_*.png` render the same `scene.xml` with shadows on and a textured
floor, and `view_live.py` opens it in MuJoCo's interactive viewer with both task
cameras in the dropdown. The dataset renders plain because shadow mapping is what
software rendering is slow at — roughly 130 img/s with shadows against 800+
without, a 6× difference on the only cost that matters during generation.

