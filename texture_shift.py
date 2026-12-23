"""Does a textured sim regime reproduce the real-photo failure inside the sim?

The `hard` detector never saw textured objects. Scored on fresh renders of `hard`
(control: same seed as its val split), `tex` and `texl`, it shows whether
textures alone (objects and table; `--regimes table` = table only) break it the way the photos do (README Step 7). Inference only, one
thread, renders go to data/<regime>/evalprobe_* (ignored).

    python texture_shift.py --out runs/texture_shift.json
"""
import argparse
import json

import numpy as np
import torch

import ap as AP
import common as C
import detector as D
import gen_dataset as GD
from train_det import predict

N = 300
SEED = 10_000          # gen_dataset's val seed: the `hard` renders equal the first N val images


def main(out, ckpt="runs/det_hard_none.pt", full_val=False, regimes=("hard", "tex", "texl")):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = D.build(ck)
    model.load_state_dict(ck["model"])
    one = lambda x: np.c_[x[:, :1], np.zeros(len(x)), x[:, 2:]]
    res = {"model": ckpt, "n": N, "seed": SEED, "regimes": {}}
    for regime in regimes:
        GD.generate(regime, N, 192, SEED, "evalprobe", "tilt")
        imgs = np.load(f"data/{regime}/evalprobe_images.npy")
        gts = np.load(f"data/{regime}/evalprobe_boxes.npy")[:, :6].astype(np.float64)
        d = predict(model, imgs, 192, k=10)
        r, ra = AP.evaluate(d, gts), AP.evaluate(one(d), one(gts), n_classes=1)
        res["regimes"][regime] = {"mAP": round(float(r["mAP"]), 4), "agnostic_mAP": round(float(ra["mAP"]), 4)}
        print(regime, res["regimes"][regime])
    if full_val:                      # all of hard/val: what a change of training regime costs on plain objects
        imgs, boxes, meta = C.load_split(".", "hard", "val")
        gts = boxes[:, :6].astype(np.float64)
        d = predict(model, imgs, meta["img_size"], k=10)
        r, ra = AP.evaluate(d, gts), AP.evaluate(one(d), one(gts), n_classes=1)
        res["hard_val"] = {"n": len(imgs), "mAP": round(float(r["mAP"]), 4), "agnostic_mAP": round(float(ra["mAP"]), 4)}
        print("hard/val", res["hard_val"])
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    a.add_argument("--ckpt", default="runs/det_hard_none.pt")
    a.add_argument("--full-val", action="store_true", help="also score all of hard/val")
    a.add_argument("--regimes", nargs="+", choices=C.REGIMES, default=["hard", "tex", "texl"])
    args = a.parse_args()
    torch.set_num_threads(1)
    main(args.out, args.ckpt, args.full_val, args.regimes)
