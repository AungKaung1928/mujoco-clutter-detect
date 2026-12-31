# mujoco-clutter-detect

[![ci](https://github.com/AungKaung1928/mujoco-clutter-detect/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/mujoco-clutter-detect/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](.github/workflows/ci.yml)

Detects boxes, cylinders and spheres on a simulated tabletop: 0.91 mAP@[.5:.95] against 0.53 for a fitted classical pipeline. Static INT8 through ONNX Runtime runs the model in 1.38 ms on one thread; in C++ end to end the detector is under the classical pipeline in all six timing runs, by 0.5–7.8 %.

![Detections on hard/val: dashed white ground truth, solid coloured predictions, centre heatmap beside each image](out/cnn_detections.png)

`hard/val`, 2000 images, 8992 objects, one training seed (0). Latency = model time, batch 1, one x86 box, idle; add 0.18 ms decode for end to end. The 1.38 ms and the other fp32 / INT8 times come from the quantisation session of 2026-09-23; step 5's own session (2026-09-06) timed the classical pipeline at 2.13 ms, so do not compare those two. Speed against the classical pipeline is the second table.

| graph | mAP@[.5:.95] | Δ mAP | ms, 1 thread | ms, 4 threads | MB |
|---|---|---|---|---|---|
| classical `bgsub+ws` (single-threaded) | 0.5322 | — | see below | — | — |
| fp32, ONNX Runtime | **0.9107** | — | 3.57 | 1.52 | 1.53 |
| INT8 static, MinMax (= Entropy, same SHA-256) | 0.9097 | −0.0010 | **1.38** | **0.61** | 0.42 |
| INT8 dynamic (activation ranges set at run time) | 0.9097 | −0.0010 | 1.82 | 1.54 | 0.41 |
| pruned 25 % channels, fine-tuned 3 ep | 0.8919 | −0.0189 | 2.84 | — | 1.02 |
| pruned 50 % channels, fine-tuned 3 ep | 0.8454 | −0.0653 | 2.42 | — | 0.58 |
| pruned 50 % + INT8 | 0.8411 | −0.0697 | 1.25 | — | 0.18 |

Timed together, one thread, first 200 `hard/val` images, ms per image, range over the runs:

| session | classical | INT8 model only | INT8 end to end | INT8 end to end vs classical |
|---|---|---|---|---|
| Python, 3 runs (`edge_vs_classical.py`) | 1.65–1.80 | 1.39–1.56 | 1.81–1.94 | 6–10 % slower |
| C++ detector, 6 runs (`cpp/bench.py --classical`) | 1.45–1.79 | 1.27–1.53 | 1.37–1.66 | 0.5–7.8 % faster |

Sim to real does not hold yet: on 50 real photos (HOPE) the `hard`-trained detector scores mAP 0.0063. Training on objects with printed-label textures helps, 0.0151 (class-agnostic 0.0084 → 0.0427, difference 0.0147 to 0.0611 at 95 %), and is still far from usable. A second training seed repeats the gain (0.0464; minus `hard` +0.0380, 0.0187 to 0.0594). Textures on the table alone show no gain (+0.0028, -0.0096 to 0.0164); labels on the objects add +0.0315 on top (0.0139 to 0.0514). That is one training seed per regime, on the photos that chose the texture: a lead, not a confirmed cause. The diagnosis is in [docs/RESULTS.md](docs/RESULTS.md#step-7--real-photos-hope-measured-2026-11-21).

## Quick start

Linux, Python 3.10+, CPU only.

```bash
git clone <this repo URL>
cd mujoco-clutter-detect
python3 -m venv .venv && . .venv/bin/activate        # first time only
pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple -r requirements.txt   # first time only
# with uv instead of the two lines above (uv stops at the first index that has a package, so it needs the strategy flag):
# uv venv --python 3.10 .venv && . .venv/bin/activate && uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
./verify.sh
# AP metric (29 hand-computed cases), target encoding, INT8 round trip: all "ok", under a minute.
# Without the 2.9 GB dataset it stops at tier 3 and prints how to render the data.
python test_readme.py   # the result numbers in this README and the main docs/RESULTS.md claims against runs/*.json (not every number in RESULTS.md)
```

Rendering the dataset, training and the timing runs: [docs/RESULTS.md, Reproducing](docs/RESULTS.md#reproducing).

## How it works

- `gen_dataset.py` renders 3-6 objects per scene in MuJoCo and reads exact boxes from the segmentation buffer.
- `detector.py`: 381k-parameter anchor-free CNN, one centre heatmap per class plus offset and size.
- `export_onnx.py`, `quantize.py`: ONNX export and static INT8; `cpp/detect_ort.cpp` runs it through the ONNX Runtime C++ API.
- `ap.py`: hand-written COCO AP@[.5:.95]; `baseline_cv.py`: the classical background-subtraction + watershed baseline.

Full steps, findings and limits: [docs/RESULTS.md](docs/RESULTS.md). Walkthrough page: https://aungkaung1928.github.io/projects/clutter-detect.html

## License

MIT, see LICENSE.
