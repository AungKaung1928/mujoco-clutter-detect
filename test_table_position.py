"""table_position.py and the two run files built with it (no rendering, no GL, no dataset).

Run:  python test_table_position.py
"""
import base64
import json
import sys

import numpy as np

import table_position as TP

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:64s} {detail}")
    if not ok:
        FAILED.append(name)


cam = TP.TiltCamera()
rng = np.random.default_rng(0)
p = np.c_[rng.uniform(-0.12, 0.12, (200, 2)), np.full(200, 0.027)]
check("point -> pixel -> point on its plane", np.abs(cam.to_plane(cam.project(p), 0.027) - p).max() < 1e-12)
check("image centre looks along the camera axis", np.allclose(cam.project(cam.pos - cam.rot[:, 2]), 96))
check("farther on the table is higher in the image", cam.project([0, 0.1, 0])[1] < cam.project([0, -0.1, 0])[1])
check("fit_height recovers the height of exact centres",
      abs(TP.fit_height(cam, np.c_[np.zeros((200, 2)), cam.project(p), cam.project(p), np.ones(200), p[:, :2]]) - 0.027) < 1e-9)
gt = np.array([[0, 0, 10, 10, 30, 30], [0, 1, 10, 10, 30, 30]], float)
det = np.array([[0, 1, 11, 10, 31, 30, 0.9], [0, 1, 10, 10, 30, 30, 0.8], [0, 0, 60, 60, 80, 80, 0.7]], float)
check("match: same class, one label once, IoU >= 0.5", list(TP.match(det, gt)) == [1, -1, -1])

w = json.load(open("runs/walkthrough.json"))
r = json.load(open("runs/table_position.json"))
check("walkthrough uses the fitted plane and threshold", w["plane_z_mm"] == round(r["plane_z_m"] * 1e3, 1) and w["threshold"] == r["score_threshold"])
xy_err, cell_ok = 0.0, True
for s in w["scenes"]:
    for v in ("plain", "painted"):
        f = s[v]["found"]
        h = np.frombuffer(base64.b64decode(s[v]["scores"]), np.uint8).reshape(48, 48)
        q = np.pad(h, 1)
        top = np.max([q[1 + a:49 + a, 1 + b:49 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
        cell_ok &= {(x, y) for y, x in np.argwhere((h == top) & (h / 255 > w["threshold"]))} == {tuple(d["cell"]) for d in f}
        for d in f:
            q_ = cam.to_plane(TP.centre(d["box"]), r["plane_z_m"])[:2] * 1e3
            xy_err = max(xy_err, np.abs(q_ - d["xy_mm"]).max())
            if d["object"] >= 0:
                xy_err = max(xy_err, abs(np.hypot(*(q_ - s["objects"][d["object"]]["xy_mm"])) - d["error_mm"]))
check("stored positions and errors follow from the stored boxes", xy_err < 0.2, f"max {xy_err:.3f} mm")
check("stored peaks = 3x3 maxima of the stored score maps", cell_ok)

doc = open("docs/RESULTS.md").read().split("### From box to table position")[1].split("\n## ")[0]
want = [f"{r['position']['median_mm']}", f"{r['position']['p95_mm']}", f"{r['position_from_labelled_boxes']['median_mm']}"]
want += [f"| {b['n']:,} | {b['median_mm']} | {b['p95_mm']} |" for b in r["by_visible_fraction"]]
want += [f"{r['found']:,} of {r['objects']:,}", f"{r['plane_z_m'] * 1e3:.0f} mm"]
want += [f"| {s['val_index']} | {len(s['plain']['found'])} of 6, 0 | {sum(d['object'] >= 0 for d in s['painted']['found'])} of 6, "
         f"{sum(d['object'] < 0 for d in s['painted']['found'])} |" for s in w["scenes"]]
missing = [x for x in want if x not in doc]
check("docs/RESULTS.md quotes the run files", not missing, " ".join(missing))
print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all passed'}")
sys.exit(1 if FAILED else 0)
