"""Which class the detector names for which real object (HOPE val), next to the same table in sim.

eval_real_hope.py reports that the `hard` model calls most confident detections `box`.
This says on what: every detection above a score is matched class-agnostically at IoU 0.5
(greedy in score order, real objects offered before ignored ones, the rule ap.py uses) and
counted by (object it sits on) x (class it was given).

    python confusion_real_hope.py --root /path/to/hope/val --out runs/real_hope_confusion.json
"""
import argparse
import json
import os

import numpy as np
import torch

import ap as AP
import common as C
import detector as D
import eval_real_hope as E
from train_det import predict

ROOT = os.path.dirname(os.path.abspath(__file__))


def confusion(dets, gts, ign, score_thr, iou_thr=0.5):
    """{object class | 'ignored' | 'nothing'} -> {predicted class: count}, plus objects found per class.

    gts (G,6) with ign (G,) as eval_real_hope.load() returns them: an ignored object appears
    once per scored class, so only its first copy is kept here."""
    first = np.ones(len(gts), bool)
    seen = set()
    for j in np.flatnonzero(ign):
        key = (gts[j, 0], *gts[j, 2:6])
        first[j] = key not in seen
        seen.add(key)
    gts, ign = gts[first], ign[first]
    rows = [*C.CLASSES, "ignored", "nothing"]
    table = {r: {c: 0 for c in C.CLASSES} for r in rows}
    dets = dets[dets[:, 6] > score_thr]
    for img in np.unique(dets[:, 0]):
        d = dets[dets[:, 0] == img]
        d = d[np.argsort(-d[:, 6], kind="stable")]
        gi = np.flatnonzero(gts[:, 0] == img)
        iou = C.boxes_iou(d[:, 2:6], gts[gi, 2:6]) if len(gi) else np.zeros((len(d), 0))
        for det, g in zip(d, AP._match(iou, ign[gi], iou_thr)):
            row = "nothing" if g < 0 else "ignored" if ign[gi[g]] else C.CLASSES[int(gts[gi[g], 1])]
            table[row][C.CLASSES[int(det[1])]] += 1
    n_obj = {c: int(((gts[:, 1] == i) & ~ign).sum()) for c, i in C.CLS_ID.items()}
    return {"objects": n_obj, "detections": int(len(dets)), "table": table}


def main(root, ckpts, out, thrs):
    imgs, gts, ign, _ = E.load(root)
    s_imgs, s_boxes, meta = C.load_split(ROOT, "hard", "val")
    s_gts = s_boxes[:, :6].astype(np.float64)
    res = {"iou": 0.5, "k": 10, "real": {}, "sim_hard_val": {}}
    for path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = D.build(ck)
        model.load_state_dict(ck["model"])
        name = os.path.basename(path)
        real, sim = predict(model, imgs, E.IMG_SIZE), predict(model, s_imgs, meta["img_size"])
        res["real"][name] = {f"score>{t}": confusion(real, gts, ign, t) for t in thrs}
        res["sim_hard_val"][name] = {f"score>{t}": confusion(sim, s_gts, np.zeros(len(s_gts), bool), t) for t in thrs}
        for where in ("real", "sim_hard_val"):
            for t, r in res[where][name].items():
                print(f"\n{name}  {where}  {t}  ({r['detections']} detections, objects {r['objects']})")
                print(f"  {'sits on':10s}" + "".join(f"{c:>10s}" for c in C.CLASSES))
                for row, v in r["table"].items():
                    print(f"  {row:10s}" + "".join(f"{v[c]:10d}" for c in C.CLASSES))
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True, help="unzipped hope/val")
    a.add_argument("--ckpt", nargs="+", default=["runs/det_hard_none.pt", "runs/det_easy_none.pt"])
    a.add_argument("--thr", nargs="+", type=float, default=[0.3, 0.02])
    a.add_argument("--out", default="")
    a = a.parse_args()
    torch.set_num_threads(2)
    main(a.root, a.ckpt, a.out, a.thr)
