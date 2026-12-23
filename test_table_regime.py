"""Regime table is texl with plain-colour objects and nothing else changed. Needs MuJoCo rendering.

It is the control for the texl training run, so any other difference would spoil the comparison.
Rendered to data/<regime>/tabletest_* (ignored).

Run:  python test_table_regime.py
"""
import os
import sys

import mujoco
import numpy as np

import common as C
import gen_dataset as G

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:62s} {detail}")
    if not ok:
        FAILED.append(name)


N, SEED = 24, 3
seen = {}          # regime -> per scene: object / table / light state just before the render, and object pixels
real = G.sample_appearance


def spy(model, rng, regime, gids, table_gid, light_id):
    real(model, rng, regime, gids, table_gid, light_id)
    bids = [model.geom_bodyid[g] for g in gids]
    name = lambda m: "" if m < 0 else mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, m)
    seen.setdefault(regime, []).append({
        "objects": np.concatenate([np.r_[model.geom_type[g], model.geom_size[g], model.body_pos[b], model.body_quat[b]]
                                   for g, b in zip(gids, bids)]),
        "table_light": np.r_[model.geom_rgba[table_gid], model.light_pos[light_id], model.light_diffuse[light_id]],
        "table_mat": name(model.geom_matid[table_gid]),
        "mats": [name(model.geom_matid[g]) for g in gids],
        "rgba": np.array([model.geom_rgba[g] for g in gids]),
        "stream": rng.bit_generator.state["state"]["state"],
    })


masks = {}
real_vis = G.visibility


def spy_vis(renderer, model, data, cam, bids, gids, placed, dis):
    masks.setdefault(current, []).append(np.isin(G.seg_ids(renderer, model, data, cam), gids[:len(placed)]))
    return real_vis(renderer, model, data, cam, bids, gids, placed, dis)


G.sample_appearance, G.visibility = spy, spy_vis
out = {}
for current in ("texl", "table"):
    G.generate(current, N, 192, SEED, "tabletest", "tilt")
    p = os.path.join(G.ROOT, "data", current, "tabletest_")
    out[current] = (np.load(p + "images.npy"), np.load(p + "boxes.npy"))

a, b = seen["texl"], seen["table"]
same = lambda k: all(np.array_equal(x[k], y[k]) for x, y in zip(a, b))
print()
check("object shapes, sizes and poses identical", len(a) == len(b) == N and same("objects"))
check("table texture, light position and strength identical", same("table_light") and same("table_mat"))
check("random stream identical after every scene", all(x["stream"] == y["stream"] for x, y in zip(a, b)))
check("labels identical (boxes, visible fraction, world pose)", np.array_equal(out["texl"][1], out["table"][1], equal_nan=True),
      f"{len(out['table'][1])} boxes")
check("every table is textured", all(x["table_mat"].startswith("mt") for x in b))
check("no object carries a texture in table", not any(m for x in b for m in x["mats"]))
n_lab = sum(bool(m) for x in a for m in x["mats"])
n_obj = sum(len(x["mats"]) for x in a)
check("about 2/3 of the objects carry one in texl", 0.5 < n_lab / n_obj < 0.85, f"{n_lab} of {n_obj}")
plain_same = [np.array_equal(p, q) for x, y in zip(a, b) for m, p, q in zip(x["mats"], x["rgba"], y["rgba"]) if not m]
check("objects left plain in texl keep the same colour", len(plain_same) > 0 and all(plain_same), f"{len(plain_same)} objects")
diff = (out["texl"][0] != out["table"][0]).any(-1)
obj = np.array(masks["table"])
check("object pixels cover the same area", np.array_equal(obj, np.array(masks["texl"])))
grown = obj.copy()                 # anti-aliasing mixes object colour into the pixel next to the outline
grown[:, 1:] |= obj[:, :-1]
grown[:, :-1] |= obj[:, 1:]
grown[:, :, 1:] |= grown[:, :, :-1].copy()
grown[:, :, :-1] |= grown[:, :, 1:].copy()
check("images differ on objects only", diff.any() and not (diff & ~grown).any(),
      f"{(diff & obj).sum()} pixels on objects, {(diff & ~obj).sum()} on outlines, {(diff & ~grown).sum()} elsewhere")
print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
sys.exit(1 if FAILED else 0)
