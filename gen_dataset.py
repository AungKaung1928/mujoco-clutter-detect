"""Render a labelled multi-object detection dataset from MuJoCo.

Labels are read out of the renderer's segmentation buffer, not annotated and not
projected by hand. That makes them exact under perspective, exact for a rotated
box silhouette, and exact about what is hidden behind what.

The occlusion label needs a second pass. The segmentation buffer says which
object won each pixel; it cannot say how many pixels an object *would* have had
alone. So for each object we re-render it with the others parked away and divide.
That is N extra renders per scene, which is the dominant cost -- so we skip it
for any object whose visible box overlaps nothing, because such an object is
provably unoccluded. Most objects in a scene are.

Usage (from the repo root, with the virtualenv active):
    python gen_dataset.py --regime hard --n 200 --smoke
    python gen_dataset.py --regime easy --n 12000
    python gen_dataset.py --regime hard --n 12000
"""
import argparse
import json
import os
import time

import numpy as np
import mujoco

import common as C

ROOT = os.path.dirname(os.path.abspath(__file__))
GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)


N_TEX = 24   # procedural textures per bank (objects, table)
N_DIS = 4    # distractor slots in regime texd: unlabeled shapes the detector must ignore


def texture_assets(seed=0, n=N_TEX, labels=False):
    """XML <asset> block: n cube textures for objects, n 2-D ones for the table.

    Fixed bank, drawn once from `seed`, so the model compiles once and each image
    only picks material ids. Builtins and the random-mark speckle follow the
    MuJoCo texture docs; the mix (checker / gradient / speckled flat) is the
    procedural-texture idea of Tobin et al. 2017 (arXiv 1703.06907), not a copy."""
    rng = np.random.default_rng(seed)
    col = lambda: " ".join(f"{v:.3f}" for v in rng.uniform(0, 1, 3))
    out = ["<asset>"]
    label = label_images(seed, n) if labels else None
    for bank, ttype in (("o", "cube"), ("t", "2d")):
        for i in range(n):
            if label is not None and bank == "o":                 # same image on all six faces
                out.append(f'<texture name="to{i}" type="cube" file="{label[i]}"/>')
                out.append(f'<material name="mo{i}" texture="to{i}"/>')
                continue
            kind = ("checker", "gradient", "flat")[i % 3]
            mark = f' mark="random" random="{rng.uniform(0.05, 0.4):.2f}" markrgb="{col()}"' if kind == "flat" else ""
            out.append(f'<texture name="t{bank}{i}" type="{ttype}" builtin="{kind}" rgb1="{col()}" rgb2="{col()}" '
                       f'width="64" height="64"{mark}/>')
            rep = f' texrepeat="{rng.integers(2, 9)} {rng.integers(2, 9)}"' if bank == "t" else ""
            out.append(f'<material name="m{bank}{i}" texture="t{bank}{i}"{rep}/>')
    out.append("</asset>")
    return "\n".join(out)


def label_images(seed=0, n=N_TEX, size=64):
    """n printed-label-like images: high-contrast bands, blocks and two thick text lines.

    The real-photo diagnostic (docs/RESULTS.md Step 7) found the objects' printed surface missing:
    flattening the real objects to one colour lifts class-agnostic mAP 5x. Objects are about
    28 px on screen, so a 64-texel face is shrunk ~3x and fine print averages away; only
    high-contrast elements a few texels wide survive (render_detail.py measures the result
    against the photos). Each colour channel is 0 or 255. Written to data/textures/ (ignored)."""
    import cv2
    out_dir = os.path.join(ROOT, "data", "textures")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    col = lambda: tuple(int(v) for v in rng.choice([0, 255], 3))
    paths = []
    for i in range(n):
        im = np.full((size, size, 3), col(), np.uint8)
        for _ in range(6):                                        # bands
            y0 = int(rng.integers(0, size))
            cv2.rectangle(im, (0, y0), (size, y0 + int(rng.integers(size // 16, size // 6))), col(), -1)
        for _ in range(20):                                       # blocks
            x, y = (int(v) for v in rng.integers(0, size, 2))
            w = int(rng.integers(size // 16, size // 5))
            cv2.rectangle(im, (x, y), (x + w, y + w), col(), -1)
        for _ in range(2):                                        # thick text lines
            txt = "".join(chr(int(c)) for c in rng.integers(65, 91, int(rng.integers(3, 7))))
            cv2.putText(im, txt, (int(rng.integers(0, size // 3)), int(rng.integers(12, size))),
                        cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 0.8)), col(), 2)
        paths.append(os.path.join(out_dir, f"label_{seed}_{i}.png"))
        cv2.imwrite(paths[-1], im)
    return paths


def make_model(img_size, regime=None):
    xml = open(os.path.join(ROOT, "scene.xml")).read()
    if regime in ("tex", "texd", "texl", "table"):       # table: same bank as texl, so the same table textures
        xml = xml.replace("<worldbody>", texture_assets(labels=regime in ("texl", "table")) + "\n<worldbody>", 1)
    if regime == "texd":
        dis = "\n".join(f'<body name="dis{i}" pos="{C.PARK_XY} {C.PARK_XY} 0">'
                         f'<geom name="dg{i}" type="capsule" size="0.02 0.02"/></body>' for i in range(N_DIS))
        xml = xml.replace("</worldbody>", dis + "\n</worldbody>", 1)
    xml = xml.replace('offwidth="256"', f'offwidth="{img_size}"')
    xml = xml.replace('offheight="256"', f'offheight="{img_size}"')
    return mujoco.MjModel.from_xml_string(xml)


def sample_object(rng):
    """One object: class, mjGeom size triple, and its half-height above the table."""
    cls = C.CLASSES[rng.integers(len(C.CLASSES))]
    if cls == "box":
        hx = rng.uniform(0.020, 0.035)
        hy = hx * rng.uniform(0.85, 1.15)
        hz = rng.uniform(0.020, 0.035)
        size, half_h, gtype = [hx, hy, hz], hz, mujoco.mjtGeom.mjGEOM_BOX
    elif cls == "cylinder":
        r = rng.uniform(0.018, 0.030)
        hz = rng.uniform(0.022, 0.040)
        size, half_h, gtype = [r, hz, 0.0], hz, mujoco.mjtGeom.mjGEOM_CYLINDER
    else:
        r = rng.uniform(0.020, 0.032)
        size, half_h, gtype = [r, 0.0, 0.0], r, mujoco.mjtGeom.mjGEOM_SPHERE
    yaw = rng.uniform(0, np.pi / 2) if C.YAW_OBSERVABLE[cls] else np.nan
    return cls, int(gtype), size, half_h, yaw


def sample_positions(rng, n):
    """Rejection sampling so objects can crowd and occlude but never interpenetrate."""
    pts = []
    for _ in range(400):
        if len(pts) == n:
            break
        p = rng.uniform(-C.XY_RANGE, C.XY_RANGE, 2)
        if all(np.linalg.norm(p - q) >= C.MIN_SEP for q in pts):
            pts.append(p)
    return pts


def sample_appearance(model, rng, regime, gids, table_gid, light_id):
    if regime == "easy":
        for k, g in enumerate(gids):
            model.geom_rgba[g] = [*C.hsv_to_rgb(k / len(C.CLASSES) % 1.0, 0.85, 0.8), 1.0]
        model.geom_rgba[table_gid] = [0.75, 0.75, 0.72, 1.0]
        model.light_pos[light_id] = [0.0, 0.0, 1.2]
        model.light_diffuse[light_id] = [0.7, 0.7, 0.7]
    else:
        for g in gids:
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [
                *C.hsv_to_rgb(rng.uniform(0, 1), rng.uniform(0.5, 1.0), rng.uniform(0.45, 1.0)), 1.0]
        g0 = rng.uniform(0.25, 0.85)
        model.geom_rgba[table_gid] = [g0, g0 * rng.uniform(0.9, 1.1), g0 * rng.uniform(0.9, 1.1), 1.0]
        model.light_pos[light_id] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.3), rng.uniform(0.9, 1.4)]
        d = rng.uniform(0.4, 1.0)
        model.light_diffuse[light_id] = [d, d, d]
        model.geom_matid[table_gid] = -1
        if regime in ("tex", "texd", "texl", "table"):
            # The material's texture replaces the colour only when the geom rgba is
            # MuJoCo's default grey, so reset it; a third of objects keep a plain hue.
            for g in gids:
                if rng.uniform() < 2 / 3:
                    mat = f"mo{rng.integers(N_TEX)}"
                    if regime == "table":                # drawn, not applied: the random stream stays texl's
                        continue
                    model.geom_matid[g] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat)
                    model.geom_rgba[g] = [0.5, 0.5, 0.5, 1.0]
            model.geom_matid[table_gid] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mt{rng.integers(N_TEX)}")
            model.geom_rgba[table_gid] = [0.5, 0.5, 0.5, 1.0]


def place(model, bid, xy, half_h, yaw):
    model.body_pos[bid] = [xy[0], xy[1], half_h]
    if np.isnan(yaw):
        model.body_quat[bid] = [1.0, 0.0, 0.0, 0.0]
    else:
        model.body_quat[bid] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def park(model, bid):
    model.body_pos[bid] = [C.PARK_XY, C.PARK_XY, 0.0]
    model.body_quat[bid] = [1.0, 0.0, 0.0, 0.0]


def seg_ids(renderer, model, data, cam):
    """Instance-id image: which geom won each pixel, -1 for background."""
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    s = renderer.render()
    renderer.disable_segmentation_rendering()
    return np.where(s[..., 1] == GEOM, s[..., 0], -1)


def sample_distractor(rng):
    """Unlabeled shape (Tremblay et al. 2018, arXiv 1804.06516): capsule or
    ellipsoid, neither of which is a class here. Returns type, size, half-height."""
    if rng.uniform() < 0.5:
        r, h = rng.uniform(0.012, 0.03), rng.uniform(0.01, 0.04)
        return int(mujoco.mjtGeom.mjGEOM_CAPSULE), [r, h, 0.0], r + h
    # longest axis >= 1.8x the shortest, so no distractor passes for a sphere
    lo = rng.uniform(0.012, 0.022)
    radii = rng.permutation([lo, rng.uniform(lo, lo * 1.8), lo * rng.uniform(1.8, 2.5)])
    return int(mujoco.mjtGeom.mjGEOM_ELLIPSOID), list(radii), radii[2]


def visibility(renderer, model, data, cam, bids, gids, placed, dis):
    """Visible px / box per object, and its unoccluded px where occlusion is possible.

    placed: [(xy, half_h, yaw)] for the k objects; dis: [(bid, gid, xy, half_h)]
    distractors. An object whose visible box touches no other visible box
    (object or distractor) cannot be occluded and keeps full_px None. Otherwise
    it is re-rendered alone, with every other object AND every distractor parked."""
    k = len(placed)
    seg = seg_ids(renderer, model, data, cam)
    vis_px = [int((seg == gids[s]).sum()) for s in range(k)]
    vis_box = [C.mask_to_box(seg == gids[s]) for s in range(k)]
    dbox = [b for b in (C.mask_to_box(seg == g) for _, g, _, _ in dis) if b is not None]
    present = [s for s in range(k) if vis_box[s] is not None]
    need_solo = set()
    for a_i, a in enumerate(present):
        for b in present[a_i + 1:]:
            if C.boxes_iou([vis_box[a]], [vis_box[b]])[0, 0] > 0:
                need_solo.update((a, b))
        if dbox and (C.boxes_iou([vis_box[a]], dbox)[0] > 0).any():
            need_solo.add(a)
    # a completely invisible object is fully occluded; measure it anyway
    need_solo |= {s for s in range(k) if vis_box[s] is None}

    full_px = dict.fromkeys(range(k), None)
    for s in sorted(need_solo):
        for t in range(k):
            if t != s:
                park(model, bids[t])
        for db, _, _, _ in dis:
            park(model, db)
        mujoco.mj_forward(model, data)
        full_px[s] = int((seg_ids(renderer, model, data, cam) == gids[s]).sum())
        for t in range(k):
            if t != s:
                place(model, bids[t], *placed[t])
        for db, _, xy, hh in dis:
            place(model, db, xy, hh, np.nan)
        mujoco.mj_forward(model, data)
    return vis_px, vis_box, full_px, len(need_solo)


def label_fraction(vis_px, vis_box, full_px):
    """Visible fraction of an object that becomes a label, or None if it is dropped:
    under MIN_VISIBLE_PX visible pixels or under MIN_VISIBLE_FRAC of its unoccluded
    area. full_px None means it could not be occluded (fraction 1)."""
    fp = full_px if full_px is not None else vis_px
    frac = float(vis_px / fp) if fp > 0 else 0.0
    if vis_box is None or vis_px < C.MIN_VISIBLE_PX or frac < C.MIN_VISIBLE_FRAC:
        return None
    return frac


def generate(regime, n, img_size, seed, split, cam, do_occlusion=True):
    model = make_model(img_size, regime)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, img_size, img_size)
    rng = np.random.default_rng(seed)

    bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(C.N_SLOTS)]
    gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g{i}") for i in range(C.N_SLOTS)]
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    light_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "l0")
    n_dis = N_DIS if regime == "texd" else 0
    dbids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"dis{i}") for i in range(n_dis)]
    dgids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"dg{i}") for i in range(n_dis)]

    outdir = os.path.join(ROOT, "data", regime)
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, split)

    imgs = np.lib.format.open_memmap(
        base + "_images.npy", mode="w+", dtype=np.uint8, shape=(n, img_size, img_size, 3))
    rows = []
    n_dropped = n_solo = 0

    t0 = time.perf_counter()
    for i in range(n):
        k = int(rng.integers(3, C.N_SLOTS + 1))
        if n_dis:
            # distractors share the no-interpenetration sampler; drawn only in texd,
            # so the random stream of every other regime is unchanged
            nd = int(rng.integers(1, n_dis + 1))
            pts = sample_positions(rng, k + nd)
            dpts, pts = pts[k:], pts[:k]
        else:
            pts, dpts = sample_positions(rng, k), []
        k = len(pts)
        objs = [sample_object(rng) for _ in range(k)]

        for s in range(C.N_SLOTS):
            if s < k:
                cls, gtype, size, half_h, yaw = objs[s]
                model.geom_type[gids[s]] = gtype
                model.geom_size[gids[s]] = size
                place(model, bids[s], pts[s], half_h, yaw)
            else:
                park(model, bids[s])
        sample_appearance(model, rng, regime, gids[:k], table_gid, light_id)
        dis = []
        for d in range(n_dis):
            if d < len(dpts):
                gtype, size, hh = sample_distractor(rng)
                model.geom_type[dgids[d]] = gtype
                model.geom_size[dgids[d]] = size
                model.geom_matid[dgids[d]] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mo{rng.integers(N_TEX)}")
                model.geom_rgba[dgids[d]] = [0.5, 0.5, 0.5, 1.0]
                place(model, dbids[d], dpts[d], hh, np.nan)
                dis.append((dbids[d], dgids[d], dpts[d], hh))
            else:
                park(model, dbids[d])
        mujoco.mj_forward(model, data)

        renderer.update_scene(data, camera=cam)
        imgs[i] = renderer.render()
        placed = [(pts[t], objs[t][3], objs[t][4]) for t in range(k)]
        vis_px, vis_box, full_px, ns = visibility(renderer, model, data, cam, bids, gids, placed, dis)
        n_solo += ns

        for s in range(k):
            cls, _, _, _, yaw = objs[s]
            frac = label_fraction(vis_px[s], vis_box[s], full_px[s])
            if frac is None:
                n_dropped += 1
                continue
            x0, y0, x1, y1 = vis_box[s]
            rows.append([i, C.CLS_ID[cls], x0, y0, x1, y1, frac,
                         pts[s][0], pts[s][1], yaw])

        if (i + 1) % 200 == 0:
            r = (i + 1) / (time.perf_counter() - t0)
            print(f"  {i+1}/{n}  {r:6.1f} img/s", flush=True)

    dt = time.perf_counter() - t0
    imgs.flush()
    boxes = np.asarray(rows, dtype=np.float32)
    np.save(base + "_boxes.npy", boxes)

    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({
            "regime": regime, "img_size": img_size, "camera": cam,
            "classes": list(C.CLASSES), "xy_range_m": C.XY_RANGE,
            "min_sep_m": C.MIN_SEP, "yaw_fold": C.YAW_FOLD,
            "box_cols": C.BOX_COLS,
            "min_visible_px": C.MIN_VISIBLE_PX, "min_visible_frac": C.MIN_VISIBLE_FRAC,
        }, f, indent=2)

    occ = boxes[:, 6]
    print(f"\n{regime}/{split}: {n} imgs at {img_size}px, camera '{cam}', in {dt:.1f}s "
          f"({n/dt:.1f} img/s), {imgs.nbytes/1e6:.0f} MB")
    print(f"  objects kept        {len(boxes)}  ({len(boxes)/n:.2f}/img), dropped {n_dropped}")
    print(f"  solo re-renders     {n_solo}  ({n_solo/n:.2f}/img)")
    print(f"  visible_frac        median {np.median(occ):.3f}   "
          f"<0.9 (occluded) {100*(occ < 0.9).mean():.1f}%   <0.5 {100*(occ < 0.5).mean():.1f}%")
    side = np.sqrt((boxes[:, 4] - boxes[:, 2]) * (boxes[:, 5] - boxes[:, 3]))
    print(f"  box size (sqrt area) median {np.median(side):.1f} px   "
          f"p5 {np.percentile(side,5):.1f}   p95 {np.percentile(side,95):.1f}")
    for ci, cn in enumerate(C.CLASSES):
        print(f"  class {cn:9s}   {(boxes[:,1]==ci).sum():6d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=C.REGIMES, required=True)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--img-size", type=int, default=192)
    ap.add_argument("--camera", default="tilt", choices=["tilt", "top"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="train split only, no val")
    a = ap.parse_args()

    generate(a.regime, a.n, a.img_size, a.seed, "train", a.camera)
    if not a.smoke:
        generate(a.regime, max(200, a.n // 6), a.img_size, a.seed + 10_000, "val", a.camera)
