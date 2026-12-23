"""Three checks on the centre-heatmap decode that need the dataset (accuracy only, no timing).

1. detector.py says no two objects share a centre cell. Counted on the labels: pairs in one
   image in the same stride-4 cell, and same-class pairs in neighbouring cells (inside one
   3x3 keep window, where the weaker peak would be suppressed).
2. Oracle: every label encoded and decoded again must score mAP 1.0. Anything lower is what
   the representation itself loses (grid, top-k, 8 slots) before any learning.
3. Tied peaks: the 3x3 keep lets two neighbouring cells with exactly the same score through.
   fp32 scores do not tie; the INT8 heatmap sits on few levels. Counted per graph, and the INT8
   mAP scored again with ties broken by cell index (diagnostic only: detector.decode and
   cpp/detect_ort.cpp are unchanged).

    python decode_checks.py --out runs/decode_checks.json      # ~1 min, 2 threads
"""
import argparse
import json
import os

import numpy as np
import torch

import ap as AP
import common as C
import detector as D
import export_onnx as E
from baseline_cv import detections
from train_det import MEAN, STD

ROOT = os.path.dirname(os.path.abspath(__file__))


def cell_pairs(boxes):
    """(same cell, same cell and class, same class in a neighbouring cell) over all images."""
    cx = np.floor((boxes[:, 2] + boxes[:, 4]) / 2 / D.STRIDE).astype(int)
    cy = np.floor((boxes[:, 3] + boxes[:, 5]) / 2 / D.STRIDE).astype(int)
    img, cls = boxes[:, 0].astype(int), boxes[:, 1].astype(int)
    same = same_cls = near_cls = 0
    for i in np.unique(img):
        r = np.flatnonzero(img == i)
        for a in range(len(r)):
            for b in r[a + 1:]:
                d = max(abs(cx[r[a]] - cx[b]), abs(cy[r[a]] - cy[b]))
                same += d == 0
                same_cls += d == 0 and cls[r[a]] == cls[b]
                near_cls += d == 1 and cls[r[a]] == cls[b]
    return int(same), int(same_cls), int(near_cls)


def oracle(boxes, n_img, grid):
    """Labels -> encode -> decode -> detections table."""
    out = []
    for i, b in enumerate(C.group_boxes(boxes, n_img)):
        hm, ind, wh, off, mask = D.encode(b[:, 1:5], b[:, 0], grid)
        dw, do = torch.zeros(1, 2, grid * grid), torch.zeros(1, 2, grid * grid)
        for j in np.flatnonzero(mask):
            dw[0, :, ind[j]], do[0, :, ind[j]] = torch.tensor(wh[j]), torch.tensor(off[j])
        bx, cl, sc = D.decode(torch.from_numpy(hm)[None], dw.view(1, 2, grid, grid), do.view(1, 2, grid, grid))
        m = sc[0] > 0.02
        out.append(detections(bx[0][m].numpy(), np.full(int(m.sum()), i), cl[0][m].numpy(), sc[0][m].numpy()))
    return np.concatenate(out)


def tied_neighbours(hm):
    """Pairs of kept peaks in neighbouring cells of one class with exactly equal score."""
    keep = (hm == torch.nn.functional.max_pool2d(hm, 3, 1, 1)) & (hm > 0.02)
    n = 0
    for c, y, x in keep[0].nonzero().tolist():
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):        # each pair once
            yy, xx = y + dy, x + dx
            if 0 <= yy < hm.shape[2] and 0 <= xx < hm.shape[3] and keep[0, c, yy, xx] and hm[0, c, yy, xx] == hm[0, c, y, x]:
                n += 1
    return n


def graph(path, imgs, gts, threads):
    s = E.sess(path, threads)
    rows = {"as_is": [], "ties_by_cell_index": []}
    ties = 0
    for i in range(len(imgs)):
        x = ((imgs[i].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        hm, wh, off = (torch.from_numpy(v) for v in s.run(None, {"image": x}))
        ties += tied_neighbours(hm)
        # lower cell index wins a tie: subtract far less than one INT8 level, in float64
        tb = hm.double() - 1e-9 * torch.arange(hm[0, 0].numel()).view(1, 1, *hm.shape[2:])
        for name, h in (("as_is", hm), ("ties_by_cell_index", tb)):
            bx, cl, sc = D.decode(h, wh, off)
            m = sc[0] > 0.02
            rows[name].append(detections(bx[0][m].numpy(), np.full(int(m.sum()), i), cl[0][m].numpy(), sc[0][m].numpy()))
    res = {"tied_neighbour_pairs_above_0.02": ties}
    for name, r in rows.items():
        d = np.concatenate(r)
        res[name] = {"mAP": round(float(AP.evaluate(d, gts)["mAP"]), 4), "detections": len(d)}
    return res


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--regime", default="hard")
    a.add_argument("--graphs", nargs="+", default=["runs/detector.onnx", "runs/detector_int8_minmax.onnx"])
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--out", default="")
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    res = {"regime": a.regime, "centre_cells": {}, "graphs": {}}
    for split in ("train", "val"):
        imgs, boxes, meta = C.load_split(ROOT, a.regime, split)
        same, same_cls, near_cls = cell_pairs(boxes)
        res["centre_cells"][split] = {"objects": len(boxes), "pairs_same_cell": same,
                                      "pairs_same_cell_same_class": same_cls,
                                      "pairs_neighbour_cell_same_class": near_cls}
    gts = boxes[:, :6].astype(np.float64)
    o = oracle(boxes, len(imgs), meta["img_size"] // D.STRIDE)
    res["oracle_val"] = {"mAP": round(float(AP.evaluate(o, gts)["mAP"]), 4), "detections": len(o), "objects": len(gts)}
    for g in a.graphs:
        res["graphs"][os.path.basename(g)] = graph(os.path.join(ROOT, g), imgs, gts, a.threads)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
