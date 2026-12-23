#!/usr/bin/env bash
# Reproduce the README's claims from a clean checkout.
#
# Tiered on purpose. The first two tiers need no dataset and no trained weights,
# so a reader can check the metric and the target encoding -- the two places a
# silent bug would invalidate every number in the README -- in under a minute.
# The later tiers need data/ (2.9 GB, gitignored) and runs/*.pt (gitignored), and
# say how to regenerate them rather than failing.
set -u
cd "$(dirname "$0")"
# Python comes from whatever environment is active. A venv is expected but not
# required; requirements.txt lists everything this repo imports.
PY="${PYTHON:-python3}"
if ! "$PY" -c 'import numpy, torch, cv2, mujoco, onnxruntime' 2>/dev/null; then
  echo "dependencies are not importable with '$PY'. From the repo root:" >&2
  echo "    python3 -m venv .venv && . .venv/bin/activate" >&2
  echo "    pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt" >&2
  exit 1
fi

# Both honour whatever is already exported. The defaults are what every number
# in the README was measured with: software GL, and a thread count held fixed
# so two runs on the same machine are comparable.
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

hr() { printf '\n=== %s ===\n' "$1"; }
have_data() { [ -f "data/hard/val_images.npy" ]; }
have_ckpt() { [ -f "runs/det_hard_none.pt" ]; }

hr "1/6  AP metric -- 29 hand-computed cases"
# Every expected value derived on paper. A test that records what the code
# printed last time proves only that the code is deterministic.
"$PY" test_ap.py || exit 1

hr "2/6  target encoding -- encode/decode are inverses; real-photo crop"
# Run before any training: this bug class does not crash, it trains to low loss
# and puts the boxes in the wrong place.
"$PY" test_detector.py || exit 1
# Real-photo preprocessing: field-of-view crop, EXIF orientation, no EXIF in
# the output. Needs no photos.
"$PY" test_prep_real.py || exit 1
"$PY" test_real_hope.py || exit 1
"$PY" test_backbone.py || exit 1
"$PY" test_table_position.py || exit 1
"$PY" test_resume.py || exit 1
"$PY" test_distractors.py || exit 1   # renders: needs MUJOCO_GL
"$PY" test_top_labels.py || exit 1    # renders: needs MUJOCO_GL
"$PY" test_occlusion.py || exit 1     # renders: needs MUJOCO_GL
"$PY" test_table_regime.py || exit 1  # renders: needs MUJOCO_GL

if ! have_data; then
  hr "3/6  edge-AI -- INT8 round trip, pruning rewiring exactness, MAC count"
  "$PY" test_edge.py || exit 1
  hr "4-6/6  skipped -- no dataset"
  cat <<'MSG'
data/ is gitignored (2.9 GB). To regenerate it (~8 min, single-threaded render,
CPU-light -- rendering is llvmpipe and uses one core):

    python gen_dataset.py --regime hard --n 200 --smoke    # check it works first
    python gen_dataset.py --regime hard --n 12000
    python gen_dataset.py --regime easy --n 12000
MSG
  exit 0
fi

hr "3/6  edge-AI -- INT8 round trip, pruning rewiring exactness, MAC count"
# Ratio-0 pruning must reproduce the original network to 1e-5: a wrong channel
# index here trains to a low loss with the wrong channels wired together.
"$PY" test_edge.py || exit 1

hr "4/6  metric end-to-end -- known inputs, known outputs"
"$PY" sanity_ap.py || exit 1

hr "5/6  classical baseline on val"
"$PY" baseline_cv.py --regime hard --methods bgsub+ws || exit 1

if have_ckpt; then
  hr "6/6  detector on val + qualitative figure"
  # Re-score the tracked checkpoint: mAP must equal runs/det_hard_none.json (README 0.9107).
  # Only the full val split can give that number, so a smaller render is scored but not judged.
  "$PY" - <<'PY' || exit 1
import json, sys
import numpy as np, torch
import ap as AP, common as C, detector as D, train_det as T
ck = torch.load("runs/det_hard_none.pt", map_location="cpu", weights_only=False)
model = D.build(ck)
model.load_state_dict(ck["model"])
imgs, boxes, meta = C.load_split(".", "hard", "val")
got = AP.evaluate(T.predict(model, imgs, meta["img_size"]), boxes[:, :6].astype(np.float64))["mAP"]
want = json.load(open("runs/det_hard_none.json"))["mAP"]
print(f"det_hard_none on hard/val: mAP {got:.4f}, tracked {want:.4f}")
n_full = json.load(open("runs/sanity_ap.json"))["n_img"]
if len(imgs) != n_full:
    print(f"  not compared: {len(imgs)} val images here, the tracked mAP is on {n_full}")
    sys.exit(0)
sys.exit(0 if abs(got - want) < 1e-6 else 1)
PY
  "$PY" view_cnn.py --ckpt runs/det_hard_none.pt --regime hard --out out/verify/cnn_detections.png || exit 1
  echo "wrote out/verify/cnn_detections.png (ignored; the tracked figure stays as committed)"
else
  hr "6/6  skipped -- no checkpoint"
  echo "runs/det_hard_none.pt is missing (it is tracked: check out the full repo). Or retrain:"
  echo "    nice -n 10 python train_det.py --regime hard --epochs 25 \\"
  echo "        --save runs/det_hard_none.json --ckpt runs/det_hard_none.pt"
  echo "~35 min on 8 threads. See docs/RESULTS.md for the thermal note."
fi


cat <<'MSG'

step 6 measurements (idle box only, record the load average; see docs/RESULTS.md):
    nice -n 10 python quantize.py --calib 200                          # ~3 min
    nice -n 10 python prune.py --ratios 0.25 0.5 --finetune-epochs 3 --int8   # ~15 min
    python edge_curve.py --out out/edge_curve.png
MSG
