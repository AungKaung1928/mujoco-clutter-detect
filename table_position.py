"""From a detected box to a position on the table, in millimetres.

The detector stops at boxes in pixels. The tilted camera's pose is known, so a pixel is
a ray, and a ray meets a horizontal plane at one point. This takes the centre of each
predicted box, follows its ray to one fixed plane, and compares the point with the
object's true position. The plane height is the single fitted number: the height that
gives the lowest median error for the *labelled* boxes of training images.

No new training. The error has two sources that this separates by visible fraction: the
box centre is not the projected object centre (also with perfect boxes), and a partly
hidden object has a box around its visible part only.

    python table_position.py                 # writes runs/table_position.json, ~1 min on 2 threads
"""
import argparse
import json

import mujoco
import numpy as np

import common as C

SCORE = 0.3          # view_cnn.py's drawing threshold
IOU = 0.5
N_FIT = 2000         # training images whose labels fix the plane height
HEIGHTS = np.arange(0.015, 0.0401, 0.0005)
VISIBLE = ((0.98, 1.001), (0.7, 0.98), (0.1, 0.7))


class TiltCamera:
    """Pose and focal length of scene.xml's `tilt` camera, read from the compiled model."""

    def __init__(self, size=192):
        import gen_dataset as GD
        m = GD.make_model(size)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "tilt")
        self.size, self.fovy = size, float(m.cam_fovy[c])
        self.pos = d.cam_xpos[c].copy()
        self.rot = d.cam_xmat[c].reshape(3, 3).copy()      # columns: right, up, backwards
        self.f = size / 2 / np.tan(np.radians(self.fovy) / 2)

    def project(self, p):
        """World point(s) -> pixel (u, v), v down."""
        q = (np.asarray(p, float) - self.pos) @ self.rot
        return np.stack([self.size / 2 - self.f * q[..., 0] / q[..., 2],
                         self.size / 2 + self.f * q[..., 1] / q[..., 2]], -1)

    def to_plane(self, uv, z):
        """Pixel(s) -> the point where the ray meets the horizontal plane at height z."""
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.size / 2) / self.f,
                      (self.size / 2 - uv[..., 1]) / self.f,
                      -np.ones(uv.shape[:-1])], -1) @ self.rot.T
        return self.pos + d * ((z - self.pos[2]) / d[..., 2])[..., None]


def centre(b):
    b = np.asarray(b, float)
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], -1)


def fit_height(cam, labels):
    """Plane height with the lowest median error for labelled box centres."""
    med = [np.median(np.linalg.norm(cam.to_plane(centre(labels[:, 2:6]), z)[:, :2] - labels[:, 7:9], axis=1))
           for z in HEIGHTS]
    return float(HEIGHTS[int(np.argmin(med))])


def match(det, gt):
    """Greedy, best score first: detection index -> label index of the same class at IoU >= 0.5, or -1."""
    out, used = np.full(len(det), -1), set()
    for i in np.argsort(-det[:, 6]):
        iou = C.boxes_iou([det[i, 2:6]], gt[:, 2:6])[0] * (gt[:, 1] == det[i, 1])
        iou[list(used)] = 0
        if len(iou) and iou.max() >= IOU:
            out[i] = int(iou.argmax())
            used.add(out[i])
    return out


def summary(mm):
    return {"n": int(len(mm)), "median_mm": round(float(np.median(mm)), 2),
            "p95_mm": round(float(np.percentile(mm, 95)), 2)}


def main(out):
    import torch
    import detector as D
    from train_det import predict
    torch.set_num_threads(2)
    cam = TiltCamera()
    _, tr, _ = C.load_split(".", "hard", "train")
    z = fit_height(cam, tr[tr[:, 0] < N_FIT])
    ck = torch.load("runs/det_hard_none.pt", map_location="cpu", weights_only=False)
    net = D.build(ck)
    net.load_state_dict(ck["model"])
    imgs, gt, _ = C.load_split(".", "hard", "val")
    det = predict(net, imgs, cam.size, thr=SCORE)
    err, vis, false = [], [], 0
    for i in range(len(imgs)):
        d, g = det[det[:, 0] == i], gt[gt[:, 0] == i]
        m = match(d, g)
        false += int((m < 0).sum())
        k = m >= 0
        p = cam.to_plane(centre(d[k, 2:6]), z)[:, :2]
        err += list(np.linalg.norm(p - g[m[k], 7:9], axis=1) * 1e3)
        vis += list(g[m[k], 6])
    err, vis = np.array(err), np.array(vis)
    lab = np.linalg.norm(cam.to_plane(centre(gt[:, 2:6]), z)[:, :2] - gt[:, 7:9], axis=1) * 1e3
    res = {"model": "runs/det_hard_none.pt", "split": "hard/val", "images": len(imgs), "objects": len(gt),
           "score_threshold": SCORE, "iou": IOU, "plane_z_m": round(z, 4), "plane_fitted_on": f"labels of hard/train[:{N_FIT}]",
           "found": len(err), "missed": len(gt) - len(err), "false": false,
           "position": summary(err), "position_from_labelled_boxes": summary(lab),
           "by_visible_fraction": [{"from": lo, "to": min(hi, 1.0), **summary(err[(vis >= lo) & (vis < hi)])} for lo, hi in VISIBLE]}
    print(json.dumps(res, indent=1))
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="runs/table_position.json")
    main(a.parse_args().out)
