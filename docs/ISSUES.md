# Issues to open on GitHub

One block per issue: title, then body. This list was written when step 6's code landed, before its full
run. Done since then, with the results in [RESULTS.md](RESULTS.md), section 6:

- the full `hard/val` run of step 6 (2,000 images)
- Percentile calibration at 200 images: it still loses more mAP than MinMax and Entropy
- INT8 drop on the pruned networks against the full one, same calibration: the drop grows with the pruning ratio
  (one fine-tuning run per ratio)
- quantization-aware training was planned only for an INT8 drop above about 0.01 mAP. The measured drop is
  0.0010, so it was not started

Open:

---

**A one-thread laptop latency is not a Jetson latency**

Every ms/img here is an x86 core with AVX2/AVX-VNNI under ONNX Runtime's CPU
provider. The deployment target is an ARM Cortex-A78 plus TensorRT, where the
INT8 path is different hardware and a different runtime. The ordering of the
graphs is expected to hold; the ratios are not. No Jetson is available to
this project, so the claim stays "1 thread, x86".

---

**Pruning saliency is BatchNorm gamma only**

Network slimming picks channels by |gamma| with no sparsity penalty during
the original training, so gammas are not driven toward zero and the ranking
is weak (on the full set, 25% global pruning took mAP from 0.9107 to 0.2199
before fine-tuning). A short L1-on-gamma fine-tune before pruning, or a Taylor/first-order
saliency, would give a better ranking. Not started.
