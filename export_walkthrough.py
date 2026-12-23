"""Every stage of the detector on a few validation pictures, as one JSON for a web figure.

Per scene: the 192 x 192 input, the 48 x 48 score map (highest of the three classes), the
peaks above 0.3 with their boxes, the point each box centre maps to on the table
(table_position.py), and its distance to the true position.

Each scene is stored twice. `plain` is the validation picture itself. `painted` is the
same scene, object for object, under the same light, with the `tex` regime's textures on
the objects and the table: the network never saw textures. The scene is rebuilt by
replaying the generator's random stream; the script stops unless the rebuilt plain
picture equals the stored one in every pixel, so only the paint differs.

    python export_walkthrough.py             # writes runs/walkthrough.json, ~10 s
"""
import argparse
import base64
import hashlib
import io
import json

import mujoco
import numpy as np
import torch
from PIL import Image

import common as C
import detector as D
import gen_dataset as GD
import table_position as TP
from train_det import MEAN, STD

VAL_SEED = 10_000                # gen_dataset's val seed
SCENES = (197, 491, 1178)        # 197 and 1178: one object more than a third hidden; 491: all six fully visible
K = 100                          # more peaks than any picture has above the threshold


class Bench:
    """One compiled model that can show a scene of the generator."""

    def __init__(self, regime, size):
        self.m = GD.make_model(size, regime)
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, size, size)
        name = lambda kind, s: mujoco.mj_name2id(self.m, kind, s)
        o = mujoco.mjtObj
        self.bid = [name(o.mjOBJ_BODY, f"obj{i}") for i in range(C.N_SLOTS)]
        self.gid = [name(o.mjOBJ_GEOM, f"g{i}") for i in range(C.N_SLOTS)]
        self.table, self.light = name(o.mjOBJ_GEOM, "table"), name(o.mjOBJ_LIGHT, "l0")

    def place(self, pts, objs):
        for s in range(C.N_SLOTS):
            if s < len(pts):
                _, gtype, size, half_h, yaw = objs[s]
                self.m.geom_type[self.gid[s]], self.m.geom_size[self.gid[s]] = gtype, size
                GD.place(self.m, self.bid[s], pts[s], half_h, yaw)
            else:
                GD.park(self.m, self.bid[s])

    def paint(self, rng, regime, k):
        GD.sample_appearance(self.m, rng, regime, self.gid[:k], self.table, self.light)

    def picture(self):
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, camera="tilt")
        return self.r.render().copy()


def png(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def stages(net, cam, z, img, gt):
    x = torch.from_numpy(((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        hm, wh, off = net(x)
    boxes, cls, score = (t[0].numpy() for t in D.decode(hm, wh, off, k=K))
    keep = score > TP.SCORE
    det = np.c_[np.zeros(keep.sum()), cls[keep], boxes[keep], score[keep]].astype(np.float64)
    m = TP.match(det, gt)
    # the cell a peak sits in, from the score map itself (the offset moves the box centre out of it)
    h = hm[0].numpy()
    cells = []
    for c, s in zip(cls[keep], score[keep]):
        y, x_ = np.argwhere(h[int(c)] == s)[0]
        cells.append([int(x_), int(y)])
    xy = cam.to_plane(TP.centre(det[:, 2:6]), z)[:, :2]
    return {"image": png(img),
            "scores": base64.b64encode(np.round(h.max(0) * 255).astype(np.uint8).tobytes()).decode(),
            "found": [{"class": int(d[1]), "score": round(float(d[6]), 3), "cell": c, "box": [round(float(v), 2) for v in d[2:6]],
                       "xy_mm": [round(float(v) * 1e3, 1) for v in p], "object": int(j),
                       "error_mm": round(float(np.linalg.norm(p - gt[j, 7:9])) * 1e3, 1) if j >= 0 else None}
                      for d, c, p, j in zip(det, cells, xy, m)]}


def main(out):
    torch.set_num_threads(1)
    with open("runs/table_position.json") as fh:
        z = json.load(fh)["plane_z_m"]
    ck = torch.load("runs/det_hard_none.pt", map_location="cpu", weights_only=False)
    net = D.build(ck)
    net.load_state_dict(ck["model"])
    net.eval()
    imgs, boxes, meta = C.load_split(".", "hard", "val")
    cam, plain, painted = TP.TiltCamera(), Bench("hard", 192), Bench("tex", 192)
    rng, res = np.random.default_rng(VAL_SEED), []
    for i in range(max(SCENES) + 1):
        k = int(rng.integers(3, C.N_SLOTS + 1))
        pts = GD.sample_positions(rng, k)
        objs = [GD.sample_object(rng) for _ in pts]
        plain.place(pts, objs)
        plain.paint(rng, "hard", len(pts))
        if i not in SCENES:
            continue
        a = plain.picture()
        if not np.array_equal(a, imgs[i]):
            raise SystemExit(f"val[{i}]: the rebuilt picture differs from data/hard/val_images.npy; nothing written")
        painted.place(pts, objs)
        painted.paint(np.random.default_rng(i), "tex", len(pts))
        painted.m.light_pos[painted.light] = plain.m.light_pos[plain.light]
        painted.m.light_diffuse[painted.light] = plain.m.light_diffuse[plain.light]
        gt = boxes[boxes[:, 0] == i].astype(np.float64)
        res.append({"val_index": i,
                    "objects": [{"class": int(g[1]), "visible": round(float(g[6]), 2),
                                 "box": [float(v) for v in g[2:6]], "xy_mm": [round(float(v) * 1e3, 1) for v in g[7:9]]} for g in gt],
                    "plain": stages(net, cam, z, a, gt), "painted": stages(net, cam, z, painted.picture(), gt)})
    res.sort(key=lambda s: SCENES.index(s["val_index"]))
    doc = {"_source": {"script": "export_walkthrough.py", "split": "hard/val", "model": "runs/det_hard_none.pt",
                       "model_sha256": hashlib.sha256(open("runs/det_hard_none.pt", "rb").read()).hexdigest(),
                       "mujoco": mujoco.__version__},
           "classes": list(C.CLASSES), "size": cam.size, "stride": D.STRIDE, "threshold": TP.SCORE, "plane_z_mm": round(z * 1e3, 1),
           "camera": {"pos_mm": [round(float(v) * 1e3, 3) for v in cam.pos], "right": [round(float(v), 6) for v in cam.rot[:, 0]],
                      "up": [round(float(v), 6) for v in cam.rot[:, 1]], "fovy": cam.fovy},
           "scenes": res}
    for s in res:
        for v in ("plain", "painted"):
            f = s[v]["found"]
            e = [d["error_mm"] for d in f if d["error_mm"] is not None]
            print(f"val[{s['val_index']}] {v:8s} objects {len(s['objects'])}  peaks {len(f)}  right {len(e)}  largest error {max(e, default=0):.1f} mm  png {len(s[v]['image']) // 1024} KB")
    with open(out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="runs/walkthrough.json")
    main(a.parse_args().out)
