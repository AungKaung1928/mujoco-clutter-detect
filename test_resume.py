"""train_det --state: a run stopped after an epoch and resumed must equal an unbroken one.

No dataset and no rendering: 40 random images stand in for data/. Weights are compared bit for bit.

Run:  python test_resume.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

import common as C
import train_det as T

rng = np.random.default_rng(0)
imgs = rng.integers(0, 256, (40, 64, 64, 3)).astype(np.uint8)
boxes = np.array([[i, i % 3, 10, 12, 40, 44, 1.0, 0, 0, 0] for i in range(40)], np.float64)
C.load_split = lambda root, regime, split: (imgs, boxes, {"img_size": 64})
T.eval_on = lambda *a: {}
torch.set_num_threads(1)


class Stop(Exception):
    pass


def run(state, ckpt, stop_after=None, lr=1e-3):
    """Train 3 epochs; stop_after=n raises at the start of epoch n+1, like a killed process."""
    real = T.DetData.__setattr__

    def hook(self, name, value):
        if name == "epoch" and stop_after is not None and value == stop_after:
            raise Stop
        real(self, name, value)
    T.DetData.__setattr__ = hook
    try:
        T.train("hard", "photo", 3, 8, lr, 8, 0, 8, "", ckpt, cross=False, state=state)
    except Stop:
        pass
    finally:
        T.DetData.__setattr__ = real


ok = True
with tempfile.TemporaryDirectory() as d:
    p = lambda n: os.path.join(d, n)
    run("", p("whole.pt"))
    run(p("s"), p("cut.pt"), stop_after=2)
    first_part_saved = os.path.exists(p("s")) and not os.path.exists(p("cut.pt"))
    run(p("s"), p("cut.pt"))
    a, b = (torch.load(p(n), weights_only=False)["model"] for n in ("whole.pt", "cut.pt"))
    same = all(torch.equal(a[k], b[k]) for k in a)
    try:
        run(p("s"), "", lr=2e-3)
        refused = False
    except SystemExit:
        refused = True
for name, good in (("stopped after epoch 2: state saved, no checkpoint", first_part_saved),
                   ("resumed weights equal the unbroken run", same),
                   ("state of another run is refused", refused)):
    print(f"  {'ok  ' if good else 'FAIL'}  {name}")
    ok &= good
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
