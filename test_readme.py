"""README headline table and the docs/RESULTS.md claims against the committed result files (no model, stdlib only).

Each row of the "graph | mAP | Δ mAP | ms 1 thread | ms 4 threads" table at the top of
README.md must equal the JSON it was copied from. Every other claim may sit in README.md
or docs/RESULTS.md (the long write-up moved there). Δ is the exact difference, rounded
(not the difference of the two rounded mAPs: that made two cells 1e-4 off before this test).

Run:  python test_readme.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def load(name):
    with open(os.path.join(HERE, "runs", name)) as f:
        return json.load(f)


with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    README_LINES = f.read().splitlines()
if README_LINES[2].startswith("[![ci]"):   # the badge line and the blank line after it are not text
    del README_LINES[2:4]
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    LINES = README_LINES + f.read().splitlines()


def row(prefix):
    for line in README_LINES:
        if line.startswith(f"| {prefix}"):
            return [c.strip().strip("*") for c in line.strip().strip("|").split("|")][1:]
    raise AssertionError(f"README row not found: {prefix}")


def delta(m, base):
    return f"{m - base:+.4f}".replace("-", "−")


mm, dyn, ent = load("quant_minmax.json"), load("quant_dynamic.json"), load("quant_entropy.json")
p25, p50 = load("prune_25.json"), load("prune_50.json")
onnx, base = load("onnx.json"), load("baseline_hard.json")
ref = mm["ref"]
B = ref["score"]["mAP"]

expected = {
    "classical `bgsub+ws`": [f"{base['bgsub+ws']['mAP']:.4f}", "—", "see below", "—"],
    "fp32, ONNX Runtime": [f"{B:.4f}", "—", f"{ref['latency_ms']['1t']:.2f}", f"{ref['latency_ms']['4t']:.2f}"],
    "INT8 static, MinMax": [f"{mm['score']['mAP']:.4f}", delta(mm["score"]["mAP"], B),
                            f"{mm['latency_ms']['1t']:.2f}", f"{mm['latency_ms']['4t']:.2f}"],
    "INT8 dynamic": [f"{dyn['score']['mAP']:.4f}", delta(dyn["score"]["mAP"], B),
                     f"{dyn['latency_ms']['1t']:.2f}", f"{dyn['latency_ms']['4t']:.2f}"],
    "pruned 25 % channels": [f"{p25['score']['mAP']:.4f}", delta(p25["score"]["mAP"], B),
                             f"{p25['latency_ms']['onnxrt_1t']:.2f}", "—"],
    "pruned 50 % channels": [f"{p50['score']['mAP']:.4f}", delta(p50["score"]["mAP"], B),
                             f"{p50['latency_ms']['onnxrt_1t']:.2f}", "—"],
    "pruned 50 % + INT8": [f"{p50['int8']['score']['mAP']:.4f}", delta(p50["int8"]["score"]["mAP"], B),
                           f"{p50['int8']['latency_ms']['onnxrt_1t']:.2f}", "—"],
}

print("README headline table")
for prefix, want in expected.items():
    got = row(prefix)[:4]
    check(prefix, got == want, f"README {got} vs JSON {want}")

mb = {"fp32, ONNX Runtime": onnx["bytes"], "INT8 static, MinMax": mm["bytes"], "INT8 dynamic": dyn["bytes"],
      "pruned 25 % channels": p25["bytes"], "pruned 50 % channels": p50["bytes"],
      "pruned 50 % + INT8": p50["int8"]["bytes"]}
for prefix, n in mb.items():
    check(f"{prefix}: MB column", row(prefix)[4] == f"{n / 1e6:.2f}", f"README {row(prefix)[4]} vs bytes {n}")
for prefix, p in (("pruned 25 % channels", p25), ("pruned 50 % channels", p50)):
    check(f"{prefix}: fine-tune epochs", any(l.startswith(f"| {prefix}, fine-tuned {p['finetune']['epochs']} ep |") for l in README_LINES))

print("claims next to the table")
check("decode time next to the table", f"add {onnx['decode_ms']:.2f} ms decode for end to end" in README_LINES[6])
mm_line = next(l for l in README_LINES if l.startswith("| INT8 static, MinMax"))
check("MinMax = Entropy (same SHA-256)", mm["sha256"] == ent["sha256"] and "same SHA-256" in mm_line)

print("key point: appearance randomisation vs augmentation (runs/ablation.json)")
ab = load("ablation.json")
en, ep, hn, hp = ab["easy/none"], ab["easy/photo"], ab["hard/none"], ab["hard/photo"]
claim = (f"drops {en['mAP']:.4f} → {en['cross']['mAP']:.4f} under appearance shift (detection rate "
         f"{en['cross']['det_rate']:.2f}); photometric augmentation recovers only to {ep['cross']['mAP']:.4f}; "
         f"on top of the randomiser it adds {hp['mAP'] - hn['mAP']:+.4f} for "
         f"{100 * (hp['train_s'] / hn['train_s'] - 1):.0f} % more training time, and the randomised model loses "
         f"only {hn['mAP'] - hn['cross']['mAP']:.3f} going back to `easy`")
check("ablation key point", claim in " ".join(LINES), f"README must contain {claim!r}")

print("key points: classical vs detector, pruning")
det, cv = load("det_hard_none.json"), load("baseline_hard.json")["bgsub+ws"]
spread = lambda apc: max(apc) - min(apc)
mmq, p25, p50 = load("quant_minmax.json"), load("prune_25.json"), load("prune_50.json")
claim = (f"per-class spread falls {spread(cv['ap_per_class']):.3f} → {spread(det['ap_per_class']):.3f} and recall on "
         f"objects under half visible goes {cv['vis_recall']['0.0-0.5']:.3f} → {det['vis_recall']['0.0-0.5']:.3f} "
         f"(n = {mmq['score']['vis_n']['0.0-0.5']})")
check("classical vs detector key point", claim in " ".join(LINES), f"README must contain {claim!r}")
fp32 = mmq["ref"]["latency_ms"]["1t"]
cut = [round(100 * (1 - p["latency_ms"]["onnxrt_1t"] / fp32)) for p in (p25, p50)]
both = p50["int8"]["latency_ms"]["onnxrt_1t"]
claim = (f"25 / 50 % of channels buy {cut[0]} / {cut[1]} % less latency "
         f"({p25['latency_ms']['onnxrt_1t']:.2f} / {p50['latency_ms']['onnxrt_1t']:.2f} ms) for "
         f"−{p25['mAP_drop']:.3f} / −{p50['mAP_drop']:.3f} mAP after fine-tuning; pruned 50 % + INT8 reaches {both:.2f} ms")
check("pruning key point", claim in " ".join(LINES) and both > 0.9 * mmq["latency_ms"]["1t"],
      f"README must contain {claim!r}; and 50 % + INT8 under 10 % faster than INT8")

print("Step 7, real photos (runs/real_hope.json)")
hope = load("real_hope.json")
for prefix, ckpt in (("| `easy` (fixed appearance) |", "det_easy_none.pt"),
                     ("| `hard` (randomised hue, table, light) |", "det_hard_none.pt")):
    m = hope["models"][ckpt]
    line = next(l for l in LINES if l.startswith(prefix))
    got = [c.strip() for c in line.strip().strip("|").split("|")][1:]
    want = [f"{m['mAP']:.4f}", f"{m['AP50']:.4f}", f"{m['AP_box']:.4f}", f"{m['AP_cylinder']:.4f}",
            f"{m['recall50_box']:.3f} / {m['recall50_cylinder']:.3f}"]
    check(prefix, got == want, f"README {got} vs JSON {want}")
k100 = load("real_hope_k100.json")
h100 = k100["models"]["det_hard_none.pt"]
sentence = (f"caps recall at {hope['max_recall_at_k']:.3f} here\n({hope['images_over_k']} of {hope['images']} photos",
            f"`hard` reaches mAP {h100['mAP']:.4f}, recall@0.5 {h100['recall50_box']:.3f} box / "
            f"{h100['recall50_cylinder']:.3f} cylinder")
check("top-10 cap and top-100 row", all(p in "\n".join(LINES) for p in sentence) and k100["k"] == 100,
      f"README must contain {sentence}")
onx = load("real_hope_onnx.json")["models"]
m = lambda n: f"{onx[n]['mAP']:.4f}"
sentence = (f"(mAP {m('detector.onnx')})", f"static INT8 (calibrated on sim images only) gives {m('detector_int8_minmax.onnx')}",
            f"dynamic INT8 {m('detector_int8_dynamic.onnx')}.")
check("real-photo ONNX rows", all(p in " ".join(" ".join(LINES).split()) for p in sentence)
      and onx["detector.onnx"] == {**onx["det_hard_none.pt"]}, f"README must contain {sentence}; fp32 ONNX row must equal torch row")
h10 = hope["models"]["det_hard_none.pt"]
agn = (f"`hard` gets mAP {h10['agnostic_mAP']:.4f} ({h10['mAP']:.4f} per class) "
       f"and recall@0.5 {h10['agnostic_recall50']:.3f}")
check("class-agnostic row", agn in "\n".join(LINES), f"README must contain {agn!r}")
c100 = k100["models"]["det_hard_none.pt"]
chance = (f"recall@0.5 {h10['chance_agnostic_recall50']:.3f} (top 10) and {c100['chance_agnostic_recall50']:.3f} (top 100)",
          f"class-agnostic mAP {h10['agnostic_mAP']:.4f} against {h10['chance_agnostic_mAP']:.4f} by chance")
hc = h10["dets_above_0.3_by_class"]
check("top-100 vs top-10 mAP under 0.001",
      all(abs(k100["models"][m]["mAP"] - hope["models"][m]["mAP"]) < 0.001 for m in hope["models"])
      and "keeping 100 peaks instead of 10 changes mAP by under 0.001" in " ".join(LINES), "")
claim = f"calls {hc['box']} of {sum(hc.values())} detections `box`"
check("score > 0.3 class counts", claim in " ".join(LINES), f"README must contain {claim!r}")
lo, hi = h10["ci95_agnostic_mAP_minus_chance_by_scene"]
check("scene bootstrap interval", lo < 0 < hi and f"difference between {lo:.4f} and {hi:.4f} (95 %)"
      in " ".join(LINES), f"README must give [{lo}, {hi}] and the interval must contain 0")
check("chance control (boxes from another scene)",
      all(p in "\n".join(LINES) for p in chance) and hope["chance_pairs_same_scene"] == 0,
      f"README must contain {chance}")
boxes, cans = hope["objects"]["box"], hope["objects"]["cylinder"]
# an ignored object is entered once per class, so two entries are one object
per_image = (boxes + cans + hope["ignored_entries"] / 2) / hope["images"]
text = "\n".join(LINES)
check("objects scored and per image",
      f"{boxes} boxes and {cans} cans scored, {per_image:.1f} objects per image" in text)
check("median object size", f"median\n{hope['object_px_median']} px at 192 px" in text)

print("Step 7, test-time corrections (runs/real_hope_gap.json)")
gap = load("real_hope_gap.json")
gh = gap["models"]["hard"]
check("gap raw row reproduces real_hope.json",
      [gh["rows"]["raw"][k] for k in ("mAP", "agnostic_mAP")] == [h10["mAP"], h10["agnostic_mAP"]])
for name, label in (("raw", "as taken"), ("colour", "colour matched (per-channel mean/std of the sim set)"),
                    ("blur", f"blurred (σ {gh['blur_sigma']} px, Laplacian variance {gh['blurred_laplacian_var_median']})"),
                    ("both", "blurred, then colour matched")):
    r = gh["rows"][name]
    row = (f"| {label} | {r['mAP']:.4f} | {r['agnostic_mAP']:.4f} | "
           f"{r['recall50_box']:.3f} / {r['recall50_cylinder']:.3f} |")
    check(f"gap row {name}", row in LINES, f"README must contain {row!r}")
stats_claim = (f"median Laplacian variance {gap['real']['laplacian_var_median']} against\n"
               f"{gh['sim']['laplacian_var_median']} for the `hard` sim set, and more saturated "
               f"({gap['real']['saturation_mean']} against {gh['sim']['saturation_mean']})")
check("gap image statistics", stats_claim in text, f"README must contain {stats_claim!r}")
d = gh["rows"]["blur"]["mAP"] - gh["rows"]["raw"]["mAP"]
check("blur moves mAP by", f"blur moves mAP by {d:.4f}" in " ".join(LINES)
      and gh["rows"]["colour"]["mAP"] < gh["rows"]["raw"]["mAP"], f"{d:.4f}; colour must be below raw")
cf = gh["confidence"]
lo, hi = cf["ci95_hit_minus_chance_by_scene"]
conf = (f"median {cf['real']['top_score_median']:.3f} (", f"{cf['sim']['top_score_median']:.3f} on the\nsim set), it keeps "
        f"{cf['real']['dets_above_thr_per_image']:.2f} detections above {cf['thr']} per photo ({cf['sim']['dets_above_thr_per_image']:.2f} in sim) "
        f"at a median side of\n{cf['real']['det_side_px_median']} px", f"{cf['hit50']:.3f} of those sit",
        f"against {cf['chance_hit50']:.3f} for the same boxes", f"{lo:.3f} to {hi:.3f} by scene bootstrap")
check("confident-detection hit rate", all(p in text for p in conf) and lo > 0, f"README must contain {conf}; CI above 0")

print("Step 7, render detail check (runs/render_detail.json)")
rd = load("render_detail.json")
st = {k: v["laplacian_var_median"] for k, v in rd["sets"].items()}
claim = (f"Median Laplacian variance is {st['tex']} for `tex` and\n{st['texd']} for `texd` against "
         f"{rd['real']['laplacian_var_median']} on the photos (`hard` {st['hard']})",
         f"(pixel noise) reaches {st['hard_aug_photo']}", f"overshoots\n({rd['sets']['tex']['saturation_mean']} against "
         f"{rd['real']['saturation_mean']})")
check("render detail check", all(p in text for p in claim) and rd["real"] == gap["real"]
      and max(st.values()) < rd["real"]["laplacian_var_median"] / 2, f"README must contain {claim}")

print("C++ detector (runs/cpp_ort.json)")
co = load("cpp_ort.json")
cp, pp, par = co["cpp_ms_p50"], co["python_ms_p50"], co["parity"]
claims = (f"same ORT {co['ort']} as the Python wheel",
          f"All {int(co['images'].split(':')[1].rstrip(']')) * 10:,} top-10 rows ({par['detections_above_thr']:,} above the 0.02 threshold)",
          f"{co['images_with_tie_at_k']} of 200 images have a tie",
          f"model only: C++ {cp['model_ms']:.3f} ms, Python {pp['model_ms']:.3f} ms",
          f"End to end: C++ {cp['e2e_ms']:.3f} ms, Python {pp['e2e_ms']:.3f} ms; decode alone is {cp['decode_ms']:.3f} ms",
          f"drops from {pp['e2e_ms'] - pp['model_ms']:.2f} ms to {cp['e2e_ms'] - cp['model_ms']:.2f} ms",
          f"match Python exactly (max difference {par['max_abs_diff']})",
          f"{co['rounds']} interleaved rounds against Python's `onnx_predict`",
          "An untracked repeat run gave",
          f"p99 is {min(co[s][k] for s in ('cpp_ms_p99', 'python_ms_p99') for k in ('model_ms', 'e2e_ms')):.1f}–"
          f"{max(co[s][k] for s in ('cpp_ms_p99', 'python_ms_p99') for k in ('model_ms', 'e2e_ms')):.1f} ms on both sides")
check("C++ detector paragraph", all(c in text for c in claims) and par["max_abs_diff"] == 0
      and par["class_mismatch"] == par["index_mismatch"] == 0, f"README must contain {claims}")

print("C++ vs classical (runs/cpp_ort_classical*.json)")
cc = [load(f"cpp_ort_classical{s}.json") for s in ("", "_r2", "_r3")]
trio = lambda k: " / ".join(f"{r[k]['e2e_ms']:.3f}" for r in cc)
claims = (f"C++ INT8 end to end {trio('cpp_ms_p50')} ms, classical {trio('classical_ms_p50')} ms, "
          f"Python INT8 end to end {trio('python_ms_p50')} ms",
          f"(load {min(r['load1'] for r in cc):.1f}–{max(r['load1'] for r in cc):.1f})",
          f"at {mm['score']['mAP']:.2f} against {base['bgsub+ws']['mAP']:.2f} mAP")
check("C++ vs classical paragraph", all(c in text for c in claims)
      and all(r["cpp_ms_p50"]["e2e_ms"] < r["classical_ms_p50"]["e2e_ms"] < r["python_ms_p50"]["e2e_ms"] for r in cc)
      and all(r["parity"]["max_abs_diff"] == 0 for r in cc), f"README must contain {claims}")

print("Step 7, detail by region (runs/real_hope_gap.json, runs/render_detail.json)")
O, B = "laplacian_var_objects_median", "laplacian_var_background_median"
rs, hs, es = gap["real_split"], gap["models"]["hard"]["sim_split"], gap["models"]["easy"]["sim_split"]
sp = rd["split"]
region = (f"{rs[O]} / {rs[B]} and the `hard` sim set {hs[O]} / {hs[B]}: the background gap\n"
          f"({rs[B] / hs[B]:.0f}×) dwarfs the object gap ({rs[O] / hs[O]:.1f}×)",
          f"distractors lift the background to {sp['texd'][B]}, `tex` leaves it at {sp['tex'][B]}",
          f"reaches {es[O]} inside its boxes on edges alone")
check("detail by region", all(p in text for p in region) and rd["real_split"] == rs
      and rs[B] / hs[B] > rs[O] / hs[O], f"README must contain {region}")

rn = gap["real"]["noise_sigma_median"]
an = rd["sets"]["hard_aug_photo"]["noise_sigma_median"]
noise = (f"σ at {rn} grey levels at most (sim {gap['models']['hard']['sim']['noise_sigma_median']}), and white noise that size adds at most 20σ² = "
         f"{20 * rn ** 2:.0f} to the\nLaplacian variance of {gap['real']['laplacian_var_median']}",
         f"matches that noise (σ {an}) and\nstill stops at {rd['sets']['hard_aug_photo']['laplacian_var_median']}")
check("noise vs texture", all(p in text for p in noise) and 20 * rn ** 2 < gap["real"]["laplacian_var_median"] / 2,
      f"README must contain {noise}")

bm = gap["models"]["hard"]["background_masked"]
gr, bl = bm["background_grey"], bm["background_blurred"]
raw = gap["models"]["hard"]["rows"]["raw"]
masked = (f"`hard` reaches mAP {gr['mAP']:.4f} (class-agnostic {gr['agnostic_mAP']:.4f}) and {gr['hit50_above_0.3']:.3f} of its confident boxes",
          f"blurred, {bl['mAP']:.4f} and {bl['hit50_above_0.3']:.3f}; as taken, {raw['mAP']:.4f} and {gap['models']['hard']['confidence']['hit50']:.3f}")
check("background-masked diagnostic", all(p in text for p in masked) and gr["mAP"] < 0.02,
      f"README must contain {masked}; and with no background mAP must stay near 0")

fl = bm["background_grey_objects_mean_colour"]
sim_agn = load("det_hard_none.json")["agnostic_mAP"]
flat = (f"lifts class-agnostic mAP from {gr['agnostic_mAP']:.4f}\nto {fl['agnostic_mAP']:.4f} and confident boxes on an object from "
        f"{gr['hit50_above_0.3']:.3f} to {fl['hit50_above_0.3']:.3f}", f"still score far below the sim's own\n{sim_agn:.4f}")
check("objects flattened diagnostic", all(p in text for p in flat) and fl["agnostic_mAP"] > 2 * gr["agnostic_mAP"]
      and fl["agnostic_mAP"] < 0.5 * sim_agn, f"README must contain {flat}")

texl = (f"Detail inside the object boxes rises to {sp['texl'][O]} against\n{sp['tex'][O]} for `tex` and {rs[O]} on the photos",)
check("texl detail", all(p in text for p in texl) and sp["tex"][O] < sp["texl"][O] < rs[O] * 1.5, f"README must contain {texl}")

ts = load("texture_shift.json")["regimes"]
shift = (f"the `hard` model scores class-agnostic mAP {ts['hard']['agnostic_mAP']:.4f} on\n`hard` renders",
         f"{ts['tex']['agnostic_mAP']:.4f} on `tex` and {ts['texl']['agnostic_mAP']:.4f} on `texl`")
check("texture shift in sim", all(p in text for p in shift) and abs(ts["hard"]["agnostic_mAP"] - 0.91) < 0.02
      and ts["texl"]["agnostic_mAP"] < 0.2, f"README must contain {shift}")

print("Pruning cause (runs/op_profile.json, runs/prune_50.json)")
op = load("op_profile.json")["graphs"]
f32, p50, nominal = op["detector.onnx"], op["detector_pruned_50.onnx"], load("prune_50.json")["macs"]
conv_ms = lambda r: sum(v for k, v in r["by_op_ms"].items() if k in ("Conv", "FusedConv"))
outside = f32["run_ms_median"] - f32["kernel_ms_mean"]
pad = 100 * (p50["conv_macs_executed"] - nominal) / nominal
slow = 100 * (1 - (p50["conv_macs_executed"] / conv_ms(p50)) / (f32["conv_macs_executed"] / conv_ms(f32)))
claims = (f"time outside the kernels is {outside:.2f} ms", f"(+{pad:.0f} % executed MACs)",
          f"run {slow:.0f} % slower per MAC")
check("pruning cause sentence", all(c in " ".join(" ".join(LINES).split()) for c in claims), f"README must contain {claims}")

print("INT8 reproduction across ORT versions (runs/quant_minmax__ort*.json)")
import hashlib
r123, r130, qm = load("quant_minmax__ort123.json"), load("quant_minmax__ort130.json"), load("quant_minmax.json")
tracked = hashlib.sha256(open(os.path.join(HERE, "runs", "detector_int8_minmax.onnx"), "rb").read()).hexdigest()
claims = (f"under ORT {r123['ort']} the INT8 file is bit-identical", f"(SHA-256 {tracked[:12]}…)",
          f"under ORT {r130['ort']} the bytes\ndiffer ({r130['sha256'][:12]}…)",
          f"mAP {r130['score']['mAP']:.6f}, {r130['score']['n_dets']:,}\ndetections")
check("INT8 reproduction note", all(c in text for c in claims) and r123["sha256"] == tracked != r130["sha256"]
      and r123["score"]["mAP"] == r130["score"]["mAP"] == qm["score"]["mAP"]
      and r130["score"]["n_dets"] == qm["score"]["n_dets"], f"README must contain {claims}")

print("C++ vs classical, six runs: low-load paragraph and README summary (runs/cpp_ort_classical*.json)")
c6 = [load(f"cpp_ort_classical{x}.json") for x in ("", "_r2", "_r3", "_r4", "_r5", "_r6")]
gap = [100 * (1 - r["cpp_ms_p50"]["e2e_ms"] / r["classical_ms_p50"]["e2e_ms"]) for r in c6]
lo3 = c6[3:]
trio3 = lambda k: " / ".join(f"{r[k]['e2e_ms']:.3f}" for r in lo3)
para = (f"C++ {trio3('cpp_ms_p50')} ms, classical {trio3('classical_ms_p50')} ms, Python {trio3('python_ms_p50')} ms",
        f"by {min(gap[:3]):.1f}–{max(gap[:3]):.1f} % under load and {min(gap[3:]):.1f}–{max(gap[3:]):.1f} % at low load")
check("six-run paragraph", all(p in text for p in para) and min(gap) > 0
      and all(r["parity"]["max_abs_diff"] == 0 for r in c6), f"RESULTS must contain {para}")
claim = f"under the classical pipeline in all six timing runs, by {min(gap):.1f}–{max(gap):.1f} %"
check("headline end-to-end qualifier", claim in " ".join(" ".join(README_LINES[:20]).split()), f"README top must contain {claim!r}")

print("README real-photo line (runs/real_hope.json)")
claim = f"on {hope['images']} real photos (HOPE) the `hard`-trained detector scores mAP {hope['models']['det_hard_none.pt']['mAP']:.4f}"
check("README real-photo line", claim in " ".join(README_LINES), f"README must contain {claim!r}")

print("README one-line summary (quant_minmax.json, baseline_hard.json)")
sq, sb = load("quant_minmax.json"), load("baseline_hard.json")
claim = (f"{sq['ref']['score']['mAP']:.2f} mAP@[.5:.95] against {sb['bgsub+ws']['mAP']:.2f} for a fitted classical pipeline. "
         f"Static INT8 through ONNX Runtime runs the model in {sq['latency_ms']['1t']:.2f} ms on one thread")
check("README summary line", claim in " ".join(README_LINES[:4]), f"README line 3 must contain {claim!r}")

print("README training-seed note (det_hard_none.json)")
seed = load("det_hard_none.json")["seed"]
check("README seed", f"one training seed ({seed})" in " ".join(README_LINES), f"README must say one training seed ({seed})")

print("one-process re-timing, three tracked runs (runs/edge_vs_classical*.json)")
ev = [load(f"edge_vs_classical{x}.json")["ms_per_img"] for x in ("", "_r2", "_r3")]
med = lambda r, k: r[k]["median"]
fast = [100 * (1 - med(r, "int8 model") / med(r, "classical bgsub+ws")) for r in ev]
slow = [100 * (med(r, "int8 end to end") / med(r, "classical bgsub+ws") - 1) for r in ev]
claim = (f"INT8 is {min(fast):.0f}–{max(fast):.0f} % faster than the classical pipeline as a model, "
         f"but end to end on one thread it is {min(slow):.0f}–{max(slow):.0f} % slower")
check("re-timing ranges", claim in text and min(slow) > 0, f"RESULTS must contain {claim!r}")
rng = lambda v: f"{min(v):.2f}–{max(v):.2f}"
CL = "classical bgsub+ws"
for want in (f"| Python, {len(ev)} runs (`edge_vs_classical.py`) | {rng([med(r, CL) for r in ev])} | {rng([med(r, 'int8 model') for r in ev])} | "
             f"{rng([med(r, 'int8 end to end') for r in ev])} | {min(slow):.0f}–{max(slow):.0f} % slower |",
             f"| C++ detector, {len(c6)} runs (`cpp/bench.py --classical`) | {rng([r['classical_ms_p50']['e2e_ms'] for r in c6])} | "
             f"{rng([r['cpp_ms_p50']['model_ms'] for r in c6])} | {rng([r['cpp_ms_p50']['e2e_ms'] for r in c6])} | "
             f"{min(gap):.1f}–{max(gap):.1f} % faster |"):
    check(f"same-session table {want[2:14]}", want in README_LINES, f"README must contain {want!r}")
want = f"timed the classical pipeline at {onnx['classical_ms']:.2f} ms, so do not compare those two"
check("the two sessions are named", want in README_LINES[6] and f"The {mm['latency_ms']['1t']:.2f} ms and" in README_LINES[6], want)
r0, r2, r3 = ev
loads = [load(f"edge_vs_classical{x}.json")["load1"] for x in ("_r2", "_r3")]
for want in (f"classical {med(r0, 'classical bgsub+ws'):.2f} ms, INT8 model only {med(r0, 'int8 model'):.2f} ms, "
             f"INT8 end to end (normalise, model, decode, threshold) {med(r0, 'int8 end to end'):.2f} ms, "
             f"fp32 model {med(r0, 'fp32 model'):.2f} ms",
             f"load {loads[0]:.2f} / {loads[1]:.2f}): classical {med(r2, 'classical bgsub+ws'):.2f} / "
             f"{med(r3, 'classical bgsub+ws'):.2f} ms, INT8 model {med(r2, 'int8 model'):.2f} / {med(r3, 'int8 model'):.2f} ms, "
             f"INT8 end to end {med(r2, 'int8 end to end'):.2f} / {med(r3, 'int8 end to end'):.2f} ms"):
    check(f"re-timing runs {want[:30]}", want in text, f"RESULTS must contain {want!r}")

# AP sanity tables (docs/RESULTS.md) against runs/sanity_ap.json (written by sanity_ap.py)
sa = load("sanity_ap.json")
k = sa["keep"]
for want in (f"**End-to-end on `hard/val`** ({sa['n_img']} images, {sa['n_obj']} objects).",
             f"| ground truth fed back as detections | **{sa['gt']:.4f}** | exactly 1 |",
             f"| correct boxes, classes shuffled | {sa['shuffled']:.4f} |",
             f"| random boxes, correct classes | {sa['random']:.4f} | 0 |",
             f"| keep 75% / 50% / 25% of the hits | {k['0.75']:.4f} / {k['0.5']:.4f} / {k['0.25']:.4f} |"):
    check(f"sanity {want[:40]}", any(want in line for line in LINES), f"RESULTS must contain {want!r}")
for d in ("0", "2", "4", "7", "12"):
    r = sa["shift"][d]
    want = f"| {d} px | {(28 - int(d)) / (28 + int(d)):.3f} | {r['mAP']:.4f} | {r['AP50']:.4f} |"
    check(f"sanity shift {d} px", want in LINES, f"RESULTS must contain {want!r}")

print("docs/RESULTS.md quantisation table, every row (runs/quant_*.json)")
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    res_lines = f.read().splitlines()
qref = load("quant_minmax.json")["ref"]
qrows = {"fp32 ORT (same pre-processed graph)": qref,
         "INT8 static, MinMax": load("quant_minmax.json"),
         "INT8 static, Percentile 99.99": load("quant_percentile.json"),
         "INT8 static, Entropy": load("quant_entropy.json"),
         "INT8 dynamic (activation ranges set at run time)": load("quant_dynamic.json")}
for label, q in qrows.items():
    d = "—" if q is qref else f"{q['score']['mAP'] - qref['score']['mAP']:+.4f}"
    want = (f"| {label} | {q['score']['mAP']:.4f} | {d} | {q['latency_ms']['1t']:.2f} | {q['latency_ms']['4t']:.2f} | "
            f"{q['bytes'] / 1e6:.2f} | {q['score']['vis_recall']['0.0-0.5']:.3f} |")
    check(f"RESULTS quant row {label}", want in res_lines, want)

print("docs/RESULTS.md detector vs classical table (det_hard_none.json, baseline_hard.json)")
dh, bh = load("det_hard_none.json"), load("baseline_hard.json")["bgsub+ws"]
for label, k in (("mAP@[.5:.95]", "mAP"), ("AP50", "AP50"), ("AP75", "AP75")):
    det_cell = f"**{dh[k]:.4f}**" if k == "mAP" else f"{dh[k]:.4f}"
    want = f"| {label} | {bh[k]:.4f} | {det_cell} | {dh[k] - bh[k]:+.3f} |"
    check(f"RESULTS det vs classical {label}", want in res_lines, want)

print("docs/RESULTS.md classical baselines table (runs/baseline_{easy,hard}.json)")
cells = [[c.strip().strip("*") for c in l.strip().strip("|").split("|")] for l in res_lines if l.startswith("| ")]
for regime in ("easy", "hard"):
    for method, x in load(f"baseline_{regime}.json").items():
        want = [method, regime, f"{x['mAP']:.4f}", f"{x['AP50']:.4f}", f"{x['AP75']:.4f}", f"{x['agnostic_mAP']:.4f}",
                f"{x['det_rate']:.4f}", f"{x['ms_per_img']:.2f}"]
        check(f"RESULTS classical {method} {regime}", want in cells, want)

print("docs/RESULTS.md recall by visible fraction (det_hard_none.json, baseline_hard.json bgsub+ws, quant_minmax.json counts)")
vn = load("quant_minmax.json")["score"]["vis_n"]
for label, k in (("≥ 0.9", "0.9-1.0"), ("0.5 – 0.9", "0.5-0.9"), ("< 0.5", "0.0-0.5")):
    want = [label, f"{vn[k]}", f"{bh['vis_recall'][k]:.3f}", f"{dh['vis_recall'][k]:.3f}"]
    check(f"RESULTS visibility row {label}", want in cells, want)

# docs/RESULTS.md opening line: fp32 end to end at 8 threads = ONNX Runtime model time + decode (runs/onnx.json)
e2e8 = onnx["latency_ms"]["onnxrt_8t"] + onnx["decode_ms"]
check("RESULTS opening: fp32 end to end, 8 threads",
      onnx["mAP_torch"] == onnx["mAP_onnx"] and
      f"fp32 end to end on 8 threads: **{e2e8:.2f} ms** against the classical {onnx['classical_ms']:.2f} ms, mAP identical "
      f"through ONNX Runtime ({onnx['mAP_onnx']:.4f} on the same 500 images)" in "\n".join(LINES))

print("docs/RESULTS.md pruning table (runs/prune_{25,50}.json, onnx.json)")
pr = {25: load("prune_25.json"), 50: load("prune_50.json")}
fw = load("onnx.json")
prows = [["full (step 3)", f"{pr[25]['params_base']:,}", f"{pr[25]['macs_base'] / 1e6:.1f} M",
          f"{pr[25]['score_base']['mAP']:.4f}", "—", f"{fw['latency_ms']['onnxrt_1t']:.2f}", f"{fw['bytes'] / 1e6:.2f}"]]
for r, p in pr.items():
    prows.append([f"pruned {r}%, global", f"{p['params']:,}", f"{p['macs'] / 1e6:.1f} M", f"{p['score_before_finetune']['mAP']:.4f}",
                  f"{p['score']['mAP']:.4f}", f"{p['latency_ms']['onnxrt_1t']:.2f}", f"{p['bytes'] / 1e6:.2f}"])
for r, p in pr.items():
    prows.append([f"pruned {r}% + INT8", f"{p['params']:,}", f"{p['macs'] / 1e6:.1f} M", "—", f"{p['int8']['score']['mAP']:.4f}",
                  f"{p['int8']['latency_ms']['onnxrt_1t']:.2f}", f"{p['int8']['bytes'] / 1e6:.2f}"])
for want in prows:
    check(f"RESULTS pruning row {want[0]}", want in cells, want)

# docs/RESULTS.md step 3 findings 3-5 (det_hard_none.json, baseline_hard.json bgsub+ws)
text3 = " ".join(LINES)
f3 = (f"AP75 {dh['AP75']:.4f} against AP50 {dh['AP50']:.4f} — a {dh['AP50'] - dh['AP75']:.4f} gap. "
      f"The baseline lost {bh['AP50'] - bh['AP75']:.3f} between the same two thresholds.")
check("RESULTS finding 3: AP75 vs AP50", f3 in text3, f3)
f4 = f"{dh['ms_per_img']:.2f} ms against the classical pipeline's {bh['ms_per_img']:.2f} ms"
check("RESULTS finding 4: detector vs classical latency", f4 in text3, f4)
st = list(dh["size_strata"].items())
cut = [k.split("-") for k, _ in st]
f5 = (f"{st[0][1]:.3f} (< {cut[0][1]} px), {st[1][1]:.3f} ({cut[1][0]}–{cut[1][1]} px), {st[2][1]:.3f} (> {cut[2][0]} px)")
check("RESULTS finding 5: size terciles", f5 in text3, f5)
f5b = f"residual {st[2][1] - st[0][1]:.3f} spread"
check("RESULTS finding 5: tercile spread", f5b in text3, f5b)

# docs/RESULTS.md step 2b findings 2-3 (runs/baseline_{easy,hard}.json)
import common as C  # noqa: E402  (numpy only)
be, bhh = load("baseline_easy.json"), load("baseline_hard.json")
text2b = " ".join(" ".join(LINES).split())
o_e, o_h = be["otsu"], bhh["otsu"]
for want in [f"Under `easy` it scores mAP {o_e['mAP']:.3f}.",
             f"mAP **{o_h['mAP']:.3f}**, a {o_e['mAP'] / o_h['mAP']:.1f}× collapse, detection rate {o_h['det_rate']:.3f}.",
             f"(box {o_h['ap_per_class'][C.CLASSES.index('box')]:.3f})"]:
    check(f"RESULTS 2b finding 2 {want[:30]}", want in text2b, want)
for m in ("bgsub", "bgsub+ws"):
    e, h = be[m]["mAP"], bhh[m]["mAP"]
    want = f"{round(100 * (1 - h / e))}% (`{m}`, {e:.3f} → {h:.3f})"
    check(f"RESULTS 2b degradation {m}", want in text2b, want)
w = bhh["bgsub+ws"]
want = (f"class-agnostic AP50 **{w['agnostic_AP50']:.3f}** against class-aware AP50 **{w['AP50']:.3f}**. "
        f"The boxes are in the right place; the label on them is wrong {round(100 * (1 - w['AP50'] / w['agnostic_AP50']))}% of the time.")
check("RESULTS 2b finding 3 agnostic vs aware", want in text2b, want)
for c in C.CLASSES:
    want = [c, f"{w['ap_per_class'][C.CLASSES.index(c)]:.3f}"]
    check(f"RESULTS 2b per-class {c}", want in cells, want)

# docs/RESULTS.md step 2b finding 4 + cost (baseline_hard.json bgsub+ws, quant_minmax.json counts)
for label, k in (("≥ 0.9", "0.9-1.0"), ("0.5 – 0.9", "0.5-0.9"), ("< 0.5", "0.0-0.5")):
    want = [label, f"{vn[k]}", f"{w['vis_recall'][k]:.3f}"]
    check(f"RESULTS 2b visibility row {label}", want in cells, want)
want = f"**Cost:** {w['ms_per_img']:.2f} ms/img for the full pipeline, single-threaded."
check("RESULTS 2b cost", want in text2b, want)

# docs/RESULTS.md step 1 hard/val row: objects and occlusion shares = the visibility counts the evaluation saw (quant_minmax.json)
nv = sum(vn.values())
want = ["`hard/val`", "2000", f"{nv}", f"{nv / 2000:.2f}",
        f"{100 * (vn['0.5-0.9'] + vn['0.0-0.5']) / nv:.1f}%", f"{100 * vn['0.0-0.5'] / nv:.1f}%"]
check("RESULTS step 1 hard/val row", any(r[:4] + r[5:7] == want for r in cells), want)  # 'dropped' is a generation count, not in runs/

# docs/RESULTS.md quantisation finding 1 (runs/quant_{minmax,entropy}.json, onnx.json classical_ms)
qm, qe = load("quant_minmax.json"), load("quant_entropy.json")
r = qm["ref"]
f1 = (f"{r['latency_ms']['1t']:.2f} → {qm['latency_ms']['1t']:.2f} ms (MinMax) / {qe['latency_ms']['1t']:.2f} ms (Entropy) on one "
      f"thread (the same file timed twice, see above), {qm['speedup_1t']:.1f}×, under the classical "
      f"{onnx['classical_ms']:.2f} ms; {r['latency_ms']['4t']:.2f} → {qm['latency_ms']['4t']:.2f} / {qe['latency_ms']['4t']:.2f} ms on four. "
      f"mAP {r['score']['mAP']:.4f} → {qm['score']['mAP']:.4f}, every class within 0.0015, recall on objects under half "
      f"visible unchanged at {qm['score']['vis_recall']['0.0-0.5']:.3f} on the same {qm['score']['vis_n']['0.0-0.5']} objects.")
check("RESULTS quant finding 1", f1 in text2b
      and f"{qe['speedup_1t']:.1f}" == f"{qm['speedup_1t']:.1f}" and qm["sha256"] == qe["sha256"]
      and max(qm["ap_drop_per_class"]) < 0.0015
      and qm["score"]["vis_recall"]["0.0-0.5"] == r["score"]["vis_recall"]["0.0-0.5"], f1)

l16a = (f"{r['latency_ms']['1t']:.2f} → {qm['latency_ms']['1t']:.2f} ms at −{qm['mAP_drop']:.4f} mAP, {qm['speedup_1t']:.1f}×, "
        f"under the classical {onnx['classical_ms']:.2f} ms")
l16b = (f"every class within 0.0015 and recall under half visible unchanged at {qm['score']['vis_recall']['0.0-0.5']:.3f}; "
        f"{r['latency_ms']['4t']:.2f} → {qm['latency_ms']['4t']:.2f} ms on four threads.")
check("RESULTS summary bullet: static INT8", l16a in text2b and l16b in text2b, (l16a, l16b))

# docs/RESULTS.md quantisation findings 3-4: dynamic INT8 and pruning (quant_dynamic.json, prune_{25,50}.json; latency vs the same reference timing)
qd = load("quant_dynamic.json")
f3 = (f"{qd['ref']['latency_ms']['1t']:.2f} → {qd['latency_ms']['1t']:.2f} ms at one thread but "
      f"{qd['latency_ms']['4t']:.2f} against {qd['ref']['latency_ms']['4t']:.2f} at four.")
check("RESULTS quant finding 3: dynamic INT8", f3 in text2b, f3)
ref1 = r["latency_ms"]["1t"]
p25, p50 = pr[25], pr[50]
pct = lambda a, b: round(100 * (1 - a / b))  # noqa: E731
f4 = (f"{round(100 * p25['ratio'])} % of channels = {pct(p25['macs'], p25['macs_base'])} % of "
      f"MACs = {pct(p25['latency_ms']['onnxrt_1t'], ref1)} % of latency ({p25['latency_ms']['onnxrt_1t']:.2f} ms) for −{p25['mAP_drop']:.3f} mAP "
      f"after {['zero', 'one', 'two', 'three'][p25['finetune']['epochs']]} epochs; "
      f"{round(100 * p50['ratio'])} % = {pct(p50['macs'], p50['macs_base'])} % of MACs = "
      f"{pct(p50['latency_ms']['onnxrt_1t'], ref1)} % of latency ({p50['latency_ms']['onnxrt_1t']:.2f} ms) for −{p50['mAP_drop']:.3f}.")
check("RESULTS quant finding 4: pruning", f4 in text2b, f4)

# docs/RESULTS.md ablation finding 5: cross-regime transfer (ablation.json <regime>/none "cross")
h, e = ab["hard/none"], ab["easy/none"]
f5x = (f"`hard/none` loses **{h['mAP'] - h['cross']['mAP']:.3f}** going to `{h['cross_regime']}` "
       f"({h['mAP']:.4f} → {h['cross']['mAP']:.4f}). `easy/none` loses **{e['mAP'] - e['cross']['mAP']:.2f}** going the other way.")
check("RESULTS ablation finding 5: cross-regime", f5x in text2b and e["cross_regime"] == "hard", f5x)

# docs/RESULTS.md ablation table and findings 2-4 (ablation.json; each row: own-regime and cross-regime val mAP)
def on(k, regime):
    return ab[k]["mAP"] if ab[k]["regime"] == regime else ab[k]["cross"]["mAP"]
for k in ab:
    tr, aug = k.split("/")
    want = [tr, aug, f"{on(k, 'easy'):.4f}", f"{on(k, 'hard'):.4f}", f"{round(ab[k]['train_s'])}"]
    check(f"RESULTS ablation row {k}", want in cells, want)
eh = lambda aug: on(f"easy/{aug}", "hard")  # noqa: E731
hn, hp, hg = ab["hard/none"], ab["hard/photo"], ab["hard/geom"]
for want in [f"{eh('none'):.3f} → {eh('photo'):.3f}, still {hn['mAP'] - eh('photo'):.2f} short of simply training on `hard` ({hn['mAP']:.3f})",
             f"{eh('none'):.3f} → {eh('geom'):.3f}, within",
             f"{hn['mAP']:.4f}, `hard/photo` {hp['mAP']:.4f}: **+{hp['mAP'] - hn['mAP']:.4f}**, for {round(100 * (hp['train_s'] / hn['train_s'] - 1))}% more training time",
             f"+{hg['mAP'] - hn['mAP']:.3f} within `hard` ({hn['mAP']:.4f} → {hg['mAP']:.4f}) and "
             f"+{on('easy/geom', 'easy') - on('easy/none', 'easy'):.3f} within `easy`"]:
    check(f"RESULTS ablation finding {want[:25]}", want in text2b, want)

# docs/RESULTS.md runtime table (onnx.json): end to end = model + decode, ratio = classical / end to end
assert f"vs classical {onnx['classical_ms']:.2f} ms |" in " ".join(LINES)
for name, key in (("ONNX Runtime", "onnxrt"), ("PyTorch eager", "torch_eager")):
    for t in (8, 4, 1):
        m = onnx["latency_ms"][f"{key}_{t}t"]
        e2e = m + onnx["decode_ms"]
        x = onnx["classical_ms"] / e2e
        want = [name, f"{t}", f"{m:.2f}", f"{e2e:.2f}", f"{x:.1f}× faster" if x > 1 else f"{x:.2f}×"]
        check(f"RESULTS runtime row {name} {t}t", want in cells, want)

# docs/RESULTS.md runtime findings 1-2 (onnx.json latency_ms)
lt = onnx["latency_ms"]
for want in [f"ORT on one thread is {lt['onnxrt_1t']:.2f} ms, eager on eight is {lt['torch_eager_8t']:.2f}.",
             f"ORT: {lt['onnxrt_1t']:.2f} → {lt['onnxrt_4t']:.2f} → {lt['onnxrt_8t']:.2f} ms for 1 → 4 → 8 threads. "
             f"{lt['onnxrt_1t'] / lt['onnxrt_4t']:.1f}× from the first four, {round(100 * (1 - lt['onnxrt_8t'] / lt['onnxrt_4t']))}% from the next four.",
             f"PyTorch eager on 8 threads ({lt['torch_eager_8t']:.2f}) is *slower* than on 4 ({lt['torch_eager_4t']:.2f})"]:
    check(f"RESULTS runtime finding {want[:30]}", want in text2b, want)

# docs/RESULTS.md closing summary (baseline_hard.json, det_hard_none.json, ablation.json, onnx.json, quant_minmax.json, prune_*.json)
spread = lambda a: max(a) - min(a)  # noqa: E731
summ = [f"classical pipeline at **mAP {w['mAP']:.3f}**",
        f"anchor-free heatmap detector at **{dh['mAP']:.3f}**, with the per-class spread collapsing from "
        f"{spread(w['ap_per_class']):.2f} to {spread(dh['ap_per_class']):.3f}",
        f"un-randomised model collapses to **{eh('none'):.2f}** under appearance shift, photometric augmentation recovers it only to "
        f"{eh('photo'):.2f}, and on top of the randomiser it adds **{hp['mAP'] - hn['mAP']:.4f}**",
        f"runs at **{e2e8:.2f} ms** end to end on 8 threads against the classical {onnx['classical_ms']:.2f} ms",
        f"from {r['latency_ms']['1t']:.2f} ms to **{qm['latency_ms']['1t']:.2f} ms** at −{qm['mAP_drop']:.4f} mAP, under the classical "
        f"{onnx['classical_ms']:.2f} ms; structured channel pruning costs {p25['mAP_drop']:.3f} to {p50['mAP_drop']:.3f} mAP for "
        f"{pct(p25['latency_ms']['onnxrt_1t'], ref1)} to {pct(p50['latency_ms']['onnxrt_1t'], ref1)} % less latency"]
for want in summ:
    check(f"RESULTS summary {want[:30]}", want in text2b, want)

# docs/RESULTS.md constants quoted from the code (gen_dataset.py, detector.py) and the n = 53 caveat (quant_minmax.json counts)
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
gen_src = open(os.path.join(HERE, "gen_dataset.py"), encoding="utf-8").read()
tv = re.search(r"g0 = rng.uniform\(([\d.]+), ([\d.]+)\)", gen_src).groups()
ov = re.search(r"hsv_to_rgb\(rng.uniform\(0, 1\), rng.uniform\([\d.]+, [\d.]+\), rng.uniform\(([\d.]+), ([\d.]+)\)\)", gen_src).groups()
want = f"table value is uniform({tv[0]}, {tv[1]}) and object value uniform({ov[0]}, {ov[1]})"
check("RESULTS 2b otsu: hard-regime value ranges = gen_dataset.py", want in text2b, want)
det_src = open(os.path.join(HERE, "detector.py"), encoding="utf-8").read()
b0 = float(re.search(r"hm.bias.data.fill_\((-?[\d.]+)\)", det_src).group(1))
cells_n = (192 // 4) ** 2
want = (f"**The heatmap bias starts at {str(b0).replace('-', '−')}** (p = {1 / (1 + math.exp(-b0)):.2f}). "
        f"{100 * (1 - (nv / 2000) / cells_n):.1f}% of the {cells_n} cells in a target map are zeros.")
check("RESULTS heatmap bias init = detector.py", want in text2b, want)
n53, rec53 = vn["0.0-0.5"], qm["score"]["vis_recall"]["0.0-0.5"]
want = (f"**n = {n53}**. That is {100 * n53 / nv:.1f}% of the dataset, and {rec53:.3f} on {n53} samples carries about "
        f"±{math.sqrt(rec53 * (1 - rec53) / n53):.2f} at one sigma.")
check("RESULTS n = 53 caveat", want in text2b, want)
want = f"a {C.MIN_SEP} m minimum separation"
check("RESULTS min separation = common.MIN_SEP", want in text2b, want)

# docs/RESULTS.md re-timing note: the two session numbers it re-checks and the accuracy gap (onnx.json, quant_minmax.json, baseline_hard.json)
for want in [f"The classical {onnx['classical_ms']:.2f} ms and the INT8 {qm['latency_ms']['1t']:.2f} ms above come from different sessions.",
             f"The accuracy gap ({qm['score']['mAP']:.2f} vs {w['mAP']:.2f} mAP) is unchanged."]:
    check(f"RESULTS re-timing note {want[:30]}", want in text2b, want)

# docs/RESULTS.md step 3 table: remaining rows, latency footnote, per-class table (det_hard_none.json, baseline_hard.json, onnx.json)
for label, k in (("class-agnostic mAP", "agnostic_mAP"), ("detection rate @.5", "det_rate")):
    want = f"| {label} | {bh[k]:.4f} | {dh[k]:.4f} | {dh[k] - bh[k]:+.3f} |"
    check(f"RESULTS det vs classical {label}", want in res_lines, want)
want = f"| latency | **{bh['ms_per_img']:.2f} ms** | {dh['ms_per_img']:.2f} ms | {dh['ms_per_img'] / bh['ms_per_img']:.1f}× *slower* |"
check("RESULTS det vs classical latency", want in res_lines, want)
eager8 = lt["torch_eager_8t"] + onnx["decode_ms"]
want = (f"{onnx['classical_ms']:.2f} ms against {eager8:.2f} ms (eager, 8 threads, decode included), "
        f"i.e. {eager8 / onnx['classical_ms']:.1f}× slower, not {dh['ms_per_img'] / bh['ms_per_img']:.1f}×.")
check("RESULTS step 3 latency footnote", want in text2b, want)
for c in C.CLASSES:
    i = C.CLASSES.index(c)
    want = [c, f"{bh['ap_per_class'][i]:.3f}", f"{dh['ap_per_class'][i]:.3f}"]
    check(f"RESULTS step 3 per-class {c}", want in cells, want)
want = ["spread", f"**{spread(bh['ap_per_class']):.3f}**", f"**{spread(dh['ap_per_class']):.3f}**"]
check("RESULTS step 3 per-class spread", [c.strip("*") for c in want] in cells, want)

# docs/RESULTS.md step 3 finding 3 (sanity_ap.json 4 px shift) and step 4 full-budget comparison (det_easy_none.json vs ablation.json easy/none)
s4 = load("sanity_ap.json")["shift"]["4"]
want = f"a uniform 4 px error leaves AP50 at {s4['AP50']:.3f} while mAP has already fallen to {s4['mAP']:.3f}"
check("RESULTS step 3 finding 3: 4 px shift", want in text2b, want)
de, ae = load("det_easy_none.json"), ab["easy/none"]
for want in [f"scores {de['mAP']:.4f} on `easy` and **{de['cross']['mAP']:.4f}** on `hard`; `hard/none` scores {dh['mAP']:.4f} on `hard`.",
             f"fixed appearance scores {ae['mAP']:.2f} on what it saw and **{ae['cross']['mAP']:.2f}** when",
             f"saw {round(100 * (de['n_fit'] / ae['n_fit'] - 1))}% more images and {round(100 * (de['epochs'] / ae['epochs'] - 1))}% more epochs than the ablation cell and gained "
             f"+{de['mAP'] - ae['mAP']:.3f} on `easy` — and **+{de['cross']['mAP'] - ae['cross']['mAP']:.3f}** on `hard`, "
             f"from {ae['cross']['mAP']:.3f} to {de['cross']['mAP']:.3f}."]:
    check(f"RESULTS step 4 {want[:30]}", want in text2b, want)

# docs/RESULTS.md step 5: subset note, finding 4, idle re-run of finding 5 (onnx.json, det_hard_none.json, baseline_hard.json)
for want in [f"({onnx['mAP_onnx']:.4f} is on a 500-image subset; the {dh['mAP']:.4f} in step 3 is the full 2000.",
             f"{e2e8:.2f} ms vs {onnx['classical_ms']:.2f} ms end to end, with mAP {onnx['mAP_onnx']:.2f} vs {w['mAP']:.2f}.",
             f"re-run idle the next morning: **{lt['onnxrt_8t']:.3f}** and **{lt['torch_eager_8t']:.3f}** — "
             f"{round(100 * (1 - lt['onnxrt_8t'] / 1.225))}% and {round(100 * (1 - lt['torch_eager_8t'] / 3.773))}% faster."]:
    check(f"RESULTS step 5 {want[:30]}", want in text2b, want)

# docs/RESULTS.md calibration findings (quant_{minmax,entropy,percentile}.json)
qp = load("quant_percentile.json")
bi = C.CLASSES.index("box")
for want in [f"(Entropy took {qe['quantize_s']:.1f} s against MinMax's {qm['quantize_s']:.1f} s)",
             f"every one of the {qm['nodes']['QuantizeLinear']} quantized activations",
             f"Percentile 99.99 costs {qp['mAP_drop']:.4f}, five times",
             f"almost all on the box class ({r['score']['ap_per_class'][bi]:.3f} → {qp['score']['ap_per_class'][bi]:.3f})"]:
    check(f"RESULTS calibration {want[:30]}", want in text2b, want)
check("RESULTS calibration: box carries most of the percentile drop", max(qp["ap_drop_per_class"]) == qp["ap_drop_per_class"][bi])

# docs/RESULTS.md step 1 scene table: placement and object-size ranges read from the generator source
fn = gen_src[gen_src.index("def sample_object"):gen_src.index("return cls,")]
pairs = [tuple(map(float, m)) for m in re.findall(r"rng.uniform\(([\d.]+), ([\d.]+)\)", fn)]
mult = re.search(r"hy = hx \* rng.uniform\(([\d.]+), ([\d.]+)\)", fn).groups()
sizes = [p for p in pairs if p != tuple(map(float, mult))]
lo, hi = min(a for a, _ in sizes), max(b for _, b in sizes)  # box y = hx x 1.15 tops out at 0.04025, same 3 dp
want = f"| object size | {lo:.3f}–{hi:.3f} m half-extent (box y = x × {float(mult[0]):.2f}–{float(mult[1]):.2f}) |"
check("RESULTS step 1 object size = gen_dataset.sample_object", want in LINES, want)
want = f"| object centres | ±{C.XY_RANGE} m square, ≥ {C.MIN_SEP} m apart |"
check("RESULTS step 1 object centres = common.py", want in LINES, want)

# docs/RESULTS.md top summary bullets (det_hard_none.json, baseline_hard.json, quant_minmax.json, onnx.json)
for want in [f"**Detector beats the fitted classical pipeline by {dh['mAP'] - w['mAP']:.2f} mAP.** {dh['mAP']:.4f} vs {w['mAP']:.4f}",
             f"**{qm['latency_ms']['1t']:.2f} ms on one thread at −{qm['mAP_drop']:.4f} mAP**, under the classical {onnx['classical_ms']:.2f} ms"]:
    check(f"RESULTS top bullet {want[:30]}", want in text2b, want)

# docs/RESULTS.md step 3 finding 1 prose: the classical per-class extremes (baseline_hard.json bgsub+ws)
want = (f"handled spheres ({w['ap_per_class'][C.CLASSES.index('sphere')]:.3f}) and failed on boxes "
        f"({w['ap_per_class'][C.CLASSES.index('box')]:.3f})")
check("RESULTS step 3 finding 1 per-class prose", want in text2b, want)

# docs/RESULTS.md pruning detail (prune_{25,50}.json)
want = (f"networks scored {p25['score_before_finetune']['mAP']:.3f} and {p50['score_before_finetune']['mAP']:.3f}: "
        f"the γ ranking")
check("RESULTS pruning: scores before fine-tuning", want in text2b, want)
want = f"Pruned 50 % + INT8 reaches {p50['int8']['latency_ms']['onnxrt_1t']:.2f} ms, under 10 % faster than static INT8 alone"
check("RESULTS pruning: 50 % + INT8", want in text2b and p50["int8"]["latency_ms"]["onnxrt_1t"] > 0.9 * qm["latency_ms"]["1t"], want)

# docs/RESULTS.md step 7 prose (real_hope.json, real_hope_onnx.json)
hh = hope["models"]["det_hard_none.pt"]
ho = load("real_hope_onnx.json")["models"]
dmax = max(abs(ho[m][k] - hh[k]) for m in ho if "int8" in m for k in ("mAP", "agnostic_mAP"))
want = (f"(mAP {ho['detector.onnx']['mAP']:.4f}), static INT8 (calibrated on sim images only) gives "
        f"{ho['detector_int8_minmax.onnx']['mAP']:.4f} and dynamic INT8 {ho['detector_int8_dynamic.onnx']['mAP']:.4f}.")
check("RESULTS step 7 ONNX/INT8 on photos", want in text2b and ho["detector.onnx"] == ho["det_hard_none.pt"], want)
for want in [f"class-agnostic recall@0.5 is {hh['agnostic_recall50']:.3f} for `hard`",
             f"most of the way down to the photos' {hh['agnostic_mAP']:.4f}, so `texl`",
             f"Objects come out at a median {hope['object_px_median']} px",
             f"the crop is the full {hope['crop_px'][0]:,} px"]:
    check(f"RESULTS step 7 {want[:30]}", want in text2b, want)
check("RESULTS step 7: INT8 moves real-photo mAP by at most 0.0004",
      "INT8 moves real-photo mAP by at most 0.0004" in text2b and round(dmax, 4) <= 0.0004, dmax)

# docs/RESULTS.md step 5 export table and findings (onnx.json, baseline_hard.json)
for label, val in (("mAP, first 500 `hard/val` images, PyTorch", f"{onnx['mAP_torch']:.4f}"),
                   ("mAP, same 500 images, ONNX Runtime", f"**{onnx['mAP_onnx']:.4f}**"),
                   ("graph", f"{onnx['bytes'] / 1e6:.2f} MB, {onnx['params']:,} params, opset 17, batch fixed at 1".replace(f"{onnx['params']:,}", f"{onnx['params']:,}".replace(",", " ")))):
    check(f"RESULTS step 5 export row {label[:20]}", f"| {label} | {val} |" in LINES, (label, val))
e2e1 = lt["onnxrt_1t"] + onnx["decode_ms"]
load1m = re.search(r"1-min load ([\d.]+)", onnx["measured"]).group(1)
for want in [f"1-minute load {load1m}, no other Python process",
             f"is {onnx['decode_ms']:.2f} ms and runtime-independent",
             f"re-timed in the same session: {onnx['classical_ms']:.2f} ms ({w['ms_per_img']:.2f} ms in step 2b, "
             f"+{round(100 * (onnx['classical_ms'] / w['ms_per_img'] - 1))}%;",
             f"node given 1 core is {e2e1 / onnx['classical_ms']:.1f}× slower than the classical pipeline",
             f"**3. Decode is {round(100 * onnx['decode_ms'] / e2e8)}% of the end-to-end latency at the best setting.** "
             f"{onnx['decode_ms']:.2f} ms against {lt['onnxrt_8t']:.2f} ms of model."]:
    check(f"RESULTS step 5 {want[:30]}", want in text2b, want)

# docs/RESULTS.md step 4/5/6 cross-references (ablation.json, det_hard_none.json, onnx.json, prune_25.json)
for want in [f"Detection rate falls to {ab['easy/none']['cross']['det_rate']:.2f}",
             f"The {dh['ms_per_img']:.2f} ms in step 3's table was taken in-process",
             f"Step 5 ended with the detector at {lt['onnxrt_1t']:.2f} ms on one thread against the classical pipeline's {onnx['classical_ms']:.2f} ms",
             f"add step 5's {onnx['decode_ms']:.2f} ms decode to every row",
             f"The {p25['macs_base'] / 1e6:.1f} M MACs and {p25['params_base']:,} parameters are counted"]:
    check(f"RESULTS cross-ref {want[:30]}", want in text2b, want)

# docs/RESULTS.md ablation wall time (runs/log_ablation.txt last line)
tot = re.search(r"total ([\d.]+) min", open(os.path.join(HERE, "runs", "log_ablation.txt"), encoding="utf-8").read()).group(1)
check("RESULTS hot-box paragraph uses the ablation's wall time",
      f"immediately after the {round(float(tot))}-minute ablation" in text2b
      and f"box had just finished {float(tot) / 60:.1f} hours ({round(float(tot))} min) at sustained" in text2b, tot)
check("RESULTS ablation wall time", f"survive. {tot} minutes" in text2b and f"**Cost.** {tot} min for eight cells." in text2b, tot)

# docs/RESULTS.md quotes the sim's median object size twice (step 1 stats, step 7 scale check); no runs/ file holds it, so the two must agree
m1 = re.search(r"([\d.]+) px, p5 [\d.]+, p95 [\d.]+ — small objects", text2b)
m7 = re.search(r"the sim's own size \(([\d.]+) px\)", text2b)
check("RESULTS sim median object size: step 1 = step 7", m1 and m7 and m1.group(1) == m7.group(1), (m1 and m1.group(1), m7 and m7.group(1)))

# docs/RESULTS.md repeats: summary bullet's one-process timing (edge_vs_classical.json) and the MinMax/Entropy timing pair (quant_*.json)
ev = load("edge_vs_classical.json")["ms_per_img"]
for want in [f"timed in one process with decode included it is {ev['int8 end to end']['median']:.2f} vs {ev['classical bgsub+ws']['median']:.2f} ms",
             f"timed twice, and the {qm['latency_ms']['1t']:.2f} against {qe['latency_ms']['1t']:.2f} ms is"]:
    check(f"RESULTS repeat {want[:30]}", want in text2b, want)

# docs/RESULTS.md C++ paragraph: load range of the three taskset runs (cpp_ort_classical_r4..r6.json)
lr = [r["load1"] for r in c6[3:]]
want = f"Three more on 2026-11-23 at load {min(lr):.1f}–{max(lr):.1f}, `taskset -c 2`"
check("RESULTS C++ taskset runs load range", want in text2b, want)

# docs/RESULTS.md runtime finding 1 headline: eager / ORT at 8 and 1 threads (onnx.json)
want = (f"**1. The runtime is worth {lt['torch_eager_8t'] / lt['onnxrt_8t']:.1f}× at 8 threads — and "
        f"{lt['torch_eager_1t'] / lt['onnxrt_1t']:.1f}× at one.**")
check("RESULTS runtime finding 1 headline", want in text2b, want)
want = f"this one {lt['torch_eager_8t'] / lt['onnxrt_8t']:.1f}× and {lt['torch_eager_1t'] / lt['onnxrt_1t']:.1f}×."
check("RESULTS block 1 note: this network's gain on 8 threads and on one", want in text2b, want)

# docs/RESULTS.md step 6 status line (quant_minmax.json measured)
mq = qm["measured"]
want = (f"on the full `hard/val` split ({mq['n_eval']} images), box idle, load average {mq['load1_at_start']:.2f} at start.**")
check("RESULTS step 6 status line", want in text2b, want)

# docs/RESULTS.md step 2b occlusion shares (quant_minmax.json counts) and the edge-curve figure's classical line (onnx.json)
want = (f"this dataset has only {round(100 * (vn['0.5-0.9'] + vn['0.0-0.5']) / nv)}% occluded objects and "
        f"{100 * vn['0.0-0.5'] / nv:.1f}% heavily occluded")
check("RESULTS 2b occlusion shares", want in text2b, want)
want = f"the classical pipeline's {onnx['classical_ms']:.2f} ms as a dashed line"
check("RESULTS edge-curve figure classical line", want in text2b, want)

# docs/RESULTS.md step 7: class collapse above score 0.3 (real_hope.json, hard model)
bc = hh["dets_above_0.3_by_class"]
want = f"above score 0.3 the `hard` model calls {bc['box']} of {sum(bc.values())} detections `box`"
check("RESULTS step 7 box collapse", want in text2b, want)

# docs/RESULTS.md step 3 finding 6: decode assumptions (decode_checks.json)
dc = load("decode_checks.json")
cc, gi, gf = dc["centre_cells"], dc["graphs"]["detector_int8_minmax.onnx"], dc["graphs"]["detector.onnx"]
check("RESULTS decode: no shared or neighbouring centre cells",
      all(v == 0 for sp in cc.values() for k, v in sp.items() if k.startswith("pairs")) and
      f"0 pairs among {cc['train']['objects']:,} train and {cc['val']['objects']:,} val objects" in text2b)
check("RESULTS decode: oracle mAP",
      f"score mAP {dc['oracle_val']['mAP']:.4f} ({dc['oracle_val']['detections']:,} of {dc['oracle_val']['objects']:,} boxes come back)" in text2b)
check("RESULTS decode: tied peaks, fp32 against INT8",
      f"the fp32 graph has {gf['tied_neighbour_pairs_above_0.02']} pairs" in text2b.replace("\n", " ") and
      f"the static INT8 graph {gi['tied_neighbour_pairs_above_0.02']}." in text2b)
want = (f"removes {gi['as_is']['detections'] - gi['ties_by_cell_index']['detections']} detections and moves INT8 mAP "
        f"from {gi['as_is']['mAP']:.4f} to {gi['ties_by_cell_index']['mAP']:.4f}")
check("RESULTS decode: tie-break changes INT8 mAP", want in text2b, want)
check("decode_checks INT8 mAP is the tracked one", f"{gi['as_is']['mAP']:.4f}" == f"{mm['score']['mAP']:.4f}")

# docs/RESULTS.md step 7: where the box calls land (real_hope_confusion.json)
cf = load("real_hope_confusion.json")
t = cf["real"]["det_hard_none.pt"]["score>0.3"]
tb = t["table"]
cells = lambda r: " | ".join(str(tb[r][c]) for c in ("box", "cylinder", "sphere"))
for label, r in ((f"on a box ({t['objects']['box']} scored)", "box"), (f"on a can ({t['objects']['cylinder']} scored)", "cylinder"),
                 ("on an ignored object", "ignored"), ("on nothing", "nothing")):
    check(f"RESULTS confusion row: {label}", f"| {label} | {cells(r)} |" in LINES, cells(r))
col = lambda tab, c: sum(tab[r][c] for r in tab)
check("confusion totals are real_hope.json's", t["detections"] == sum(bc.values()) and
      all(col(tb, c) == bc[c] for c in bc), t["detections"])
want = (f"{tb['nothing']['box']} of the {col(tb, 'box')} `box` calls sit on no object, and a confident detection "
        f"finds only {sum(tb['cylinder'].values())} of the {t['objects']['cylinder']} cans (all {tb['cylinder']['box']} called `box`, none `cylinder`)")
check("RESULTS confusion: box calls on nothing, cans found", want in text2b and tb["cylinder"]["cylinder"] == 0, want)
sh = cf["sim_hard_val"]["det_hard_none.pt"]["score>0.3"]["table"]
on = lambda tab: sum(tab[r][c] for r in ("box", "cylinder", "sphere") for c in tab[r])
want = (f"names {sum(sh[c][c] for c in ('box', 'cylinder', 'sphere')):,} of {on(sh):,} matched objects correctly and its "
        f"{sum(sh['nothing'].values())} unmatched detections split {' / '.join(str(sh['nothing'][c]) for c in ('box', 'cylinder', 'sphere'))}")
check("RESULTS confusion: hard model in sim", want in text2b, want)
se = cf["sim_hard_val"]["det_easy_none.pt"]["score>0.3"]["table"]
want = (f"calls {se['cylinder']['box']} of the {sum(se['cylinder'].values()):,} cylinders it finds and {se['sphere']['box']} of the "
        f"{sum(se['sphere'].values())} spheres `box`, names only {se['box']['cylinder'] + se['box']['sphere']} of "
        f"{sum(se['box'].values()):,} found boxes anything else, and {se['nothing']['box']} of its {sum(se['nothing'].values())} "
        f"unmatched detections are `box`")
check("RESULTS confusion: easy model on hard sim", want in text2b, want)
bgm = load("real_hope_gap.json")["models"]["hard"]["background_masked"]
want = (f"from {bgm['background_grey']['hit50_above_0.3']:.3f} to "
        f"{bgm['background_grey_objects_mean_colour']['hit50_above_0.3']:.3f}, which fits")
check("RESULTS confusion: masking rows quoted", want in text2b, want)

# docs/RESULTS.md step 7: the texl training run (real_hope_texl.json and its confusion / texture-shift files)
rt = load("real_hope_texl.json")
mh, mt, pr = rt["models"]["det_hard_none.pt"], rt["models"]["det_texl_none.pt"], rt["paired"]
check("texl: hard row equals real_hope.json", mh == hh)
ci = lambda v: f"{v[0]:.4f} to {v[1]:.4f}"
ch, ct = (m["ci95_agnostic_mAP_minus_chance_by_scene"] for m in (mh, mt))
rule = ct[0] > 0 and pr["ci95_by_scene"][0] > 0
check("texl: verdict follows the rule", rule == ("By the rule above, the `texl` model transfers better" in text2b), (ct, pr))
for row in (f"| mAP@[.5:.95], per class | {mh['mAP']:.4f} | {mt['mAP']:.4f} |",
            f"| class-agnostic mAP | {mh['agnostic_mAP']:.4f} | {mt['agnostic_mAP']:.4f} |",
            f"| minus chance, 95 % by scene (rule 1) | {ci(ch)} | {ci(ct)} |",
            f"| `texl` minus `hard`, same draws, 95 % (rule 2) | | +{pr['agnostic_mAP_difference']:.4f} ({ci(pr['ci95_by_scene'])}) |",
            f"| class-agnostic recall@0.5 (chance) | {mh['agnostic_recall50']:.3f} ({mh['chance_agnostic_recall50']:.3f}) | "
            f"{mt['agnostic_recall50']:.3f} ({mt['chance_agnostic_recall50']:.3f}) |",
            f"| recall@0.5 box / cylinder | {mh['recall50_box']:.3f} / {mh['recall50_cylinder']:.3f} | "
            f"{mt['recall50_box']:.3f} / {mt['recall50_cylinder']:.3f} |"):
    check(f"texl row: {row[:45]}", row in LINES, row)
tx = load("real_hope_confusion_texl.json")["real"]["det_texl_none.pt"]["score>0.3"]
tt = tx["table"]
for label, r in (("on a box", "box"), ("on a can", "cylinder"), ("on an ignored object", "ignored"), ("on nothing", "nothing")):
    row = f"| {label}, `texl` model | {' | '.join(str(tt[r][c]) for c in ('box', 'cylinder', 'sphere'))} |"
    check(f"texl confusion row: {label}", row in LINES, row)
cans, boxes = sum(tt["cylinder"].values()), sum(tt["box"].values())
want = (f"`box` calls on no object fall from {tb['nothing']['box']} to {tt['nothing']['box']}, and confident detections find "
        f"{cans} of the {tx['objects']['cylinder']} cans instead of {sum(tb['cylinder'].values())}.")
check("texl: box calls on nothing, cans found", want in text2b, want)
want = (f"{tt['cylinder']['box']} of those {cans} are called `box`, and confident hits on boxes stay flat "
        f"({sum(tb['box'].values())} before, {boxes} now). Half of the confident detections "
        f"({sum(tt['nothing'].values())} of {tx['detections']}) still sit on nothing")
check("texl: naming, boxes, nothing", want in text2b, want)
st = load("texture_shift_texl.json")
for r in ("hard", "tex", "texl"):
    row = f"| 300 `{r}` renders | {ts[r]['agnostic_mAP']:.4f} | {st['regimes'][r]['agnostic_mAP']:.4f} |"
    check(f"texl in sim: {r}", row in LINES, row)
want = f"on all {st['hard_val']['n']:,} `hard/val` images falls from {det['mAP']:.4f} to {st['hard_val']['mAP']:.4f}"
check("texl: cost on plain objects", want in text2b, want)
want = (f"printed-label textures helps, {mt['mAP']:.4f} (class-agnostic {mh['agnostic_mAP']:.4f} → {mt['agnostic_mAP']:.4f}, "
        f"difference {ci(pr['ci95_by_scene'])} at 95 %)")
check("texl: README sentence", want in text2b, want)

# docs/RESULTS.md step 7: table-only textures in the sim, and the plan for that control
sh_h, sh_t = (load(f"texture_shift_table{x}.json")["regimes"] for x in ("", "_texl"))
for r, o, tb_ in (("hard", "plain", "plain"), ("table", "plain", "textured"), ("texl", "labels", "textured")):
    row = f"| `{r}` | {o} | {tb_} | {sh_h[r]['agnostic_mAP']:.4f} | {sh_t[r]['agnostic_mAP']:.4f} |"
    check(f"table-only row: {r}", row in LINES, row)
check("table-only files repeat texture_shift*.json", all(sh_h[r] == ts[r] and sh_t[r] == st["regimes"][r] for r in ("hard", "texl")))
a0, a1, a2 = (sh_h[r]["agnostic_mAP"] for r in ("hard", "table", "texl"))
check("table-only: 'does most of the damage'", f"falls to {a1:.4f}. In the sim the textured table alone does most of the damage" in text2b
      and a0 - a1 > (a0 - a2) / 2, (a0, a1, a2))
lo, hi = pr["ci95_by_scene"]
se = (hi - lo) / (2 * 1.96)
want = f"{lo:.4f} to {hi:.4f}, is {hi - lo:.4f} wide, a standard error of about {se:.3f}"
check("control plan: width and standard error", want in text2b, want)
want = f"observed difference of about {1.96 * se:.3f} or more, and a true difference must be near {2.8 * se:.3f}"
check("control plan: detectable difference", want in text2b, want)

# "How it works" names the model size; the tracked checkpoint's count is the source
# gen_dataset.py draws integers(3, N_SLOTS + 1) objects per scene
check("How it works: objects per scene", f"renders 3-{C.N_SLOTS} objects per scene" in " ".join(LINES), C.N_SLOTS)
check("How it works: detector params", f"`detector.py`: {round(det['params'] / 1000)}k-parameter" in " ".join(LINES), det["params"])

# test_ap.py's case count is quoted in five places; the result lines it prints are the source
out = subprocess.run([sys.executable, "test_ap.py"], capture_output=True, text=True).stdout
n_ap = len(re.findall(r"^  (?:ok|FAIL) ", out, re.M))
for path, times in (("README.md", 1), ("docs/RESULTS.md", 2), ("verify.sh", 1), (".github/workflows/ci.yml", 1)):
    quoted = re.findall(r"(\d+) hand-computed", open(path).read())
    check(f"AP case count in {path}", quoted == [str(n_ap)] * times, f"{quoted} against {n_ap}")

print("README counts and timing conditions against the run files")
README_TEXT = "\n".join(README_LINES)
objects = load("decode_checks.json")["oracle_val"]["objects"]
check("README object count (decode_checks.json, table_position.json)",
      f", {objects} objects," in README_TEXT and load("table_position.json")["objects"] == objects, f"run files say {objects}")
threads = sorted(int(k.rstrip("t")) for k in load("quant_minmax.json")["latency_ms"])
check("README table header names the measured thread counts (quant_minmax.json)",
      "| " + " | ".join(f"ms, {t} thread{'s' if t > 1 else ''}" for t in threads) + " |" in README_TEXT, f"latency_ms keys {threads}")
py_runs = [load(f"edge_vs_classical{r}.json") for r in ("", "_r2", "_r3")]
cpp_runs = [load(f"cpp_ort_classical{r}.json") for r in ("", "_r2", "_r3", "_r4", "_r5", "_r6")]
n_img = {r["n_images"] for r in py_runs} | {int(r["images"].split("[:")[1].rstrip("]")) for r in cpp_runs}
n_thr = {r["threads"] for r in py_runs + cpp_runs}
check("README timing sentence: image count and thread count of all 9 timing runs",
      n_thr == {1} and len(n_img) == 1 and f"Timed together, one thread, first {min(n_img)} `hard/val` images" in README_TEXT,
      f"images {sorted(n_img)}, threads {sorted(n_thr)}")

print("docs/RESULTS.md sentences that no check read (found by changing each number in turn)")
with open(os.path.join(HERE, "docs", "RESULTS.md"), encoding="utf-8") as f:
    RES = " ".join(f.read().split())
B, D, E, AB, O, T = (load("baseline_hard.json")["bgsub+ws"], load("det_hard_none.json"), load("det_easy_none.json"),
                     load("ablation.json"), load("onnx.json"), load("table_position.json"))
vis_n = load("quant_minmax.json")["score"]["vis_n"]
size = [D["size_strata"][k] for k in sorted(D["size_strata"], key=lambda k: float(k.split("-")[0]))]
cuts = sorted(float(k.split("-")[0]) for k in D["size_strata"])[1:]
en, ep, eg, hn, hp = (AB[k] for k in ("easy/none", "easy/photo", "easy/geom", "hard/none", "hard/photo"))
lat = O["latency_ms"]
sci = lambda x: f"{x:.1e}".replace("e-0", "e-")
strata = T["by_visible_fraction"]
for name, want in [
    ("2b: agnostic against class-aware AP50", f"class-agnostic AP50 **{B['agnostic_AP50']:.3f}** against class-aware AP50 **{B['AP50']:.3f}**"),
    ("2b: recall by visibility", f"| ≥ 0.9 | {vis_n['0.9-1.0']} | {B['vis_recall']['0.9-1.0']:.3f} | | 0.5 – 0.9 | {vis_n['0.5-0.9']} | "
                                 f"{B['vis_recall']['0.5-0.9']:.3f} |"),
    ("2b: cost", f"**Cost:** {B['ms_per_img']:.2f} ms/img for the full pipeline"),
    ("3: occluded sample", f"**n = {vis_n['0.0-0.5']}**. That is {100 * vis_n['0.0-0.5'] / sum(vis_n.values()):.1f}% of the dataset, and "
                           f"{D['vis_recall']['0.0-0.5']:.3f} on {vis_n['0.0-0.5']} samples"),
    ("3: AP75 against AP50", f"AP75 {D['AP75']:.4f} against AP50 {D['AP50']:.4f} — a {D['AP50'] - D['AP75']:.4f} gap. "
                             f"The baseline lost {B['AP50'] - B['AP75']:.3f} between"),
    ("3: eager latency", f"{D['ms_per_img']:.2f} ms against the classical pipeline's {B['ms_per_img']:.2f} ms"),
    ("3: size terciles", f"By size tercile: {size[0]:.3f} (< {cuts[0]} px), {size[1]:.3f} ({cuts[0]}–{cuts[1]} px), {size[2]:.3f} (> {cuts[1]} px)"),
    ("4: full-budget models", f"`easy/none` scores {E['mAP']:.4f} on `easy` and **{E['cross']['mAP']:.4f}** on `hard`; "
                              f"`hard/none` scores {D['mAP']:.4f} on `hard`"),
    ("4: photometric", f"{en['cross']['mAP']:.3f} → {ep['cross']['mAP']:.3f}, still {hn['mAP'] - ep['cross']['mAP']:.2f} short of simply "
                       f"training on `hard` ({hn['mAP']:.3f})"),
    ("4: geometric", f"{en['cross']['mAP']:.3f} → {eg['cross']['mAP']:.3f}, within"),
    ("4: photometric on top of the randomiser", f"`hard/none` {hn['mAP']:.4f}, `hard/photo` {hp['mAP']:.4f}: **{hp['mAP'] - hn['mAP']:+.4f}**, "
                                                f"for {100 * (hp['train_s'] / hn['train_s'] - 1):.0f}% more training time"),
    ("4: transfer to easy", f"loses **{hn['mAP'] - hn['cross']['mAP']:.3f}** going to `easy` ({hn['mAP']:.4f} → {hn['cross']['mAP']:.4f}). "
                            f"`easy/none` loses **{en['mAP'] - en['cross']['mAP']:.2f}** going"),
    ("5: export difference per head", "heatmap {}, size {}, offset {} |".format(*map(sci, O["max_diff"]))),
    ("5: decode time", f"is {O['decode_ms']:.2f} ms and runtime-independent"),
    ("5: runtime ratio", f"worth {lat['torch_eager_8t'] / lat['onnxrt_8t']:.1f}× at 8 threads — and {lat['torch_eager_1t'] / lat['onnxrt_1t']:.1f}× at one"),
    ("5: thread scaling", f"ORT: {lat['onnxrt_1t']:.2f} → {lat['onnxrt_4t']:.2f} → {lat['onnxrt_8t']:.2f} ms for 1 → 4 → 8 threads. "
                          f"{lat['onnxrt_1t'] / lat['onnxrt_4t']:.1f}× from the first four, "
                          f"{100 * (1 - lat['onnxrt_8t'] / lat['onnxrt_4t']):.0f}% from the next four"),
    ("5: end to end against classical", f"{lat['onnxrt_8t'] + O['decode_ms']:.2f} ms vs {O['classical_ms']:.2f} ms end to end, "
                                        f"with mAP {D['mAP']:.2f} vs {B['mAP']:.2f}"),
    ("table position: plane and matching", f"number, {1000 * T['plane_z_m']:.0f} mm"),
    ("table position: thresholds", f"detections above {T['score_threshold']}, matched to the same class at IoU {T['iou']} (`runs/table_position.json`"),
    ("table position: headline", f"Over the {T['found']:,} of {T['objects']:,} objects it finds, the median is {T['position']['median_mm']} mm and the p95 "
                                 f"{T['position']['p95_mm']} mm. The labelled boxes give {T['position_from_labelled_boxes']['median_mm']} mm"),
]:
    check(f"RESULTS {name}", want in RES, want)
for r, label in zip(strata, ("≥ 98 %", "70–98 %", "10–70 %")):
    check(f"RESULTS table position: objects {label} visible", (round(100 * r["from"]), round(100 * r["to"])) ==
          tuple(int(x) for x in (label.replace("≥ ", "").replace(" %", "") + ("–100" if "≥" in label else "")).split("–"))
          and f"| {label} | {r['n']:,} | {r['median_mm']} | {r['p95_mm']} |" in RES, str(r))

H, H100, HT = load("real_hope.json"), load("real_hope_k100.json"), load("real_hope_texl.json")
hh, he, hh100 = H["models"]["det_hard_none.pt"], H["models"]["det_easy_none.pt"], H100["models"]["det_hard_none.pt"]
TS, TST, TSX = (load(f"texture_shift{t}.json")["regimes"] for t in ("", "_table", "_texl"))
lo, hi = hh["ci95_agnostic_mAP_minus_chance_by_scene"]
for name, want in [
    ("7: objects scored", f"{H['objects']['box']} boxes and {H['objects']['cylinder']} cans scored"),
    ("7: top-10 recall cap", f"caps recall at {H['max_recall_at_k']} here ({H['images_over_k']} of {H['images']} photos have more than {H['k']} scored objects)"),
    ("7: top 100", f"`hard` reaches mAP {hh100['mAP']:.4f}, recall@0.5 {hh100['recall50_box']:.3f} box / {hh100['recall50_cylinder']:.3f} cylinder"),
    ("7: chance recall", f"recall@0.5 {hh['chance_agnostic_recall50']:.3f} (top 10) and {hh100['chance_agnostic_recall50']:.3f} (top 100)"),
    ("7: against chance", f"class-agnostic mAP {hh['agnostic_mAP']:.4f} against {hh['chance_agnostic_mAP']:.4f} by chance"),
    ("7: scene interval", f"puts the difference between {lo:.4f} and {hi:.4f} (95 %)"),
    ("7: randomisation helps", f"box recall {100 * he['recall50_box']:.0f}% → {100 * hh['recall50_box']:.0f}%)"),
    ("7: randomisation ratio", f"(mAP {he['mAP']:.4f} → {hh['mAP']:.4f}, roughly 30×, box recall"),
    ("7: ratio bounds from four decimals", f"lie between {(hh['mAP'] - 5e-5) / (he['mAP'] + 5e-5):.0f}× and "
                                           f"{(hh['mAP'] + 5e-5) / (he['mAP'] - 5e-5):.0f}×"),
    ("7: textures in the sim", f"class-agnostic mAP {TS['hard']['agnostic_mAP']:.4f} on `hard` renders (the first 300 val images, pixel for pixel), "
                               f"{TS['tex']['agnostic_mAP']:.4f} on `tex` and {TS['texl']['agnostic_mAP']:.4f} on `texl`"),
    ("7: textured table alone", f"falls to {TST['table']['agnostic_mAP']:.4f}."),
    ("7: labels take it from there", f"to {TST['texl']['agnostic_mAP']:.4f}. The photos behave differently"),
    ("7: sim gap closed, photos barely", f"({TS['texl']['agnostic_mAP']:.4f} to {TSX['texl']['agnostic_mAP']:.4f}) moves the photos only from "
                                         f"{hh['agnostic_mAP']:.4f} to {HT['models']['det_texl_none.pt']['agnostic_mAP']:.4f}"),
]:
    check(f"RESULTS {name}", want in RES, want)
check("RESULTS 7: 'roughly 30×' lies inside the bounds the four decimals allow",
      (hh["mAP"] - 5e-5) / (he["mAP"] + 5e-5) <= 30 <= (hh["mAP"] + 5e-5) / (he["mAP"] - 5e-5), f"{hh['mAP']} / {he['mAP']}")

print("docs/RESULTS.md step 6 settings and counts, and repeated result numbers, each built from its run file")
QM, QP, QE, QD = (load(f"quant_{m}.json") for m in ("minmax", "percentile", "entropy", "dynamic"))
P25, P50 = load("prune_25.json"), load("prune_50.json")
HOT, DE, DT, RD, WT, EV, CO, SA = (load(f"{n}.json") for n in ("onnx_after_ablation", "det_easy_none", "det_texl_none", "render_detail",
                                                                "walkthrough", "edge_vs_classical", "cpp_ort", "sanity_ap"))
CF = load("real_hope_confusion.json")
CH, CX = CF["real"]["det_hard_none.pt"]["score>0.3"], load("real_hope_confusion_texl.json")["real"]["det_texl_none.pt"]["score>0.3"]
N_TS, N_TST = load("texture_shift.json")["n"], load("texture_shift_table.json")["n"]
words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ref1t = QM["ref"]["latency_ms"]["1t"]
less = lambda p: round(100 * (1 - p["latency_ms"]["onnxrt_1t"] / ref1t))  # noqa: E731
points = words[round(100 * (P50["score_base"]["mAP"] - P50["int8"]["score"]["mAP"]))]
hot, n_vis = HOT["latency_ms"], sum(vis_n.values())
occluded = 100 * (vis_n["0.5-0.9"] + vis_n["0.0-0.5"]) / n_vis
log_fit = lambda name: [int(x) for x in re.search(r"fit (\d+) tune (\d+)",  # noqa: E731
                                                   open(os.path.join(HERE, "runs", name), encoding="utf-8").read()).groups()]
(fit, tune), (fit_t, tune_t) = log_fit("log_hard_none.txt"), log_fit("log_texl_none.txt")
cell_n, cell_ep = {AB[k]["n_fit"] for k in AB}, {AB[k]["epochs"] for k in AB}
first_n = lambda s: int(re.search(r"\[:(\d+)\]", s).group(1))  # noqa: E731
check("step 6 run files share calibration set, timing sample and fine-tune length",
      len({q["calib_images"] for q in (QM, QP, QE)}) == 1 and {q["calib_split"] for q in (QM, QP, QE)} == {"train"}
      and len({x["measured"]["n_time"] for x in (QM, QP, QE, QD, P25, P50)}) == 1
      and P25["finetune"]["epochs"] == P50["finetune"]["epochs"] and "int8" in P25 and "int8" in P50)
check("ablation cells share one budget; texl training set as in its log", len(cell_n) == 1 and len(cell_ep) == 1 and fit_t == DT["n_fit"],
      (cell_n, cell_ep, fit_t))
for name, want in [
    ("6a: calibration images", f"MinMax, Percentile (99.99) and Entropy — on the same {QM['calib_images']} training images."),
    ("6a: command", f"`nice -n 10 python quantize.py --calib {QM['calib_images']}` → `runs/quant_{{minmax,percentile,entropy,dynamic}}.json`"),
    ("6a: timing sample", f"Every number in the table is one sample of {QM['measured']['n_time']} images"),
    ("6b: command", f"`nice -n 10 python prune.py --ratios {P25['ratio']} {P50['ratio']} --finetune-epochs {P25['finetune']['epochs']} --int8` "
                    f"→ `runs/prune_{{25,50}}.json`"),
    ("6 finding 2: calibration size", f"): with {QP['calib_images']} images the percentile clip"),
    ("6 finding 2: percentile against the others", f"Percentile 99.99 costs {QP['mAP_drop']:.4f}, "
                                                   f"{words[round(QP['mAP_drop'] / QM['mAP_drop'])]} times the others"),
    ("6 finding 4: points of mAP", f"under 10 % faster than static INT8 alone, for {points} points of mAP"),
    ("key point: points of mAP", f"under 10 % faster than INT8 alone, for {points} points of mAP"),
    ("step list 6: pruning", f"physically removed costs {P25['mAP_drop']:.3f} / {P50['mAP_drop']:.3f} mAP for {less(P25)} / {less(P50)} % less latency"),
    ("step list 2b: baseline", f"done, mAP {B['mAP']:.3f} on `hard`. Metric before"),
    ("step list 3: detector", f"done, mAP {D['mAP']:.3f} on `hard` against the baseline's {B['mAP']:.3f}."),
    ("step list 4: photometric", f"buys **{hp['mAP'] - hn['mAP']:+.4f} mAP** — nothing"),
    ("step list 5: end to end", f"**{lat['onnxrt_8t'] + O['decode_ms']:.2f} ms** end to end on 8 threads against the classical pipeline's "
                                f"{O['classical_ms']:.2f} ms. Block 1's"),
    ("re-timing: images and rounds", f"the same {EV['n_images']} `hard/val` images, {EV['rounds']} interleaved rounds (`edge_vs_classical.py`"),
    ("re-timing: the claim it withdraws", f'"under the classical {O["classical_ms"]:.2f} ms with room to spare"'),
    ("C++: threads, images, rounds", f"{CO['threads']} thread, batch 1, the first {first_n(CO['images'])} `hard/val` images, "
                                     f"{CO['rounds']} interleaved rounds against Python's"),
    ("limits: occlusion shares", f"Only {round(occluded)} % of objects are occluded and {100 * vis_n['0.0-0.5'] / n_vis:.1f} % past half"),
    ("1: occlusion shares", f"Only {round(occluded)}% of objects are occluded at all and {100 * vis_n['0.0-0.5'] / n_vis:.1f}% are occluded past half."),
    ("2a: tercile cuts", f"Terciles at {cuts[0]} and {cuts[1]} px show"),
    ("2a: cost line counts", f"for {SA['n_img']} images × {SA['n_obj']} objects × {len(C.CLASSES)} classes × "
                             f"{len(load('ap_by_iou.json')['iou_thrs'])} IoU thresholds."),
    ("3: training set (log_hard_none.txt)", f"{D['params']:,} parameters. Trained on {fit:,} images with {tune:,} held out of *train*"),
    ("3: epochs", f"at the very end**. {D['epochs']} epochs, Adam + OneCycle"),
    ("4: budget per cell", f"{min(cell_n)} training images, {min(cell_ep)} epochs, same seed, same schedule"),
    ("4: full-budget settings", "({} images, {}–{} epochs)".format(f"{DE['n_fit']:,}".replace(",", " "), DE["epochs"], D["epochs"])),
    ("4: dataset size", f"for a {min(cell_n)}-image dataset: flip and shift are extra placements, which the randomiser only samples {min(cell_n)} times"),
    ("4: cost of the photometric cells", f"({ep['train_s']:.0f} s vs {en['train_s']:.0f} s)"),
    ("5 finding 5: the discarded run (onnx_after_ablation.json)", f"recorded ORT-8t **{hot['onnxrt_8t']:.3f} ms** and eager-8t **{hot['torch_eager_8t']:.3f} ms**"),
    ("5 finding 5: idle against discarded", f"**{lat['onnxrt_8t']:.3f}** and **{lat['torch_eager_8t']:.3f}** — "
                                            f"{round(100 * (1 - lat['onnxrt_8t'] / hot['onnxrt_8t']))}% and "
                                            f"{round(100 * (1 - lat['torch_eager_8t'] / hot['torch_eager_8t']))}% faster."),
    ("7: photos", f"runs both detectors on the {H['images']} labelled validation photos"),
    ("7: photos behind the interval", f"by chance, but the {H['images']} photos come from"),
    ("7: top k of the table", f"keeps the sim's top {H['k']} detections per image"),
    ("7: top k of the second run", f"With the top {H100['k']} (`--k {H100['k']}`,"),
    ("7: renders per set", f"`runs/render_detail.json`, {RD['n']} renders each"),
    ("7: renders per regime", f"`runs/texture_shift.json`, {N_TS} fresh renders each"),
    ("7: renders, table regime", f"`runs/texture_shift_table.json`, {N_TST} renders)"),
    ("7: confusion matching", f"matched class-agnostically at IoU {CF['iou']} to the object it sits on"),
    ("7: hard model detections", f"| `hard` model, {CH['detections']} detections above 0.3 |"),
    ("7: cylinder recall", f"Cylinder recall is {hh['recall50_cylinder']:.0f} because"),
    ("7: texl training set (log_texl_none.txt)", f"{fit_t + tune_t:,} rendered images ({fit_t:,} fit, {tune_t:,} tune), {DT['epochs']} epochs, batch 32, "
                                                 f"peak learning rate 2.5e-3, width {DT['width']}, no augmentation, seed {DT['seed']}."),
    ("7: texl measurement", f"Measured on the {HT['images']} HOPE photos, once: `eval_real_hope.py`, top {HT['k']} detections per image, "
                            f"{HT['paired']['draws']} scene draws."),
    ("7: texl table header", f"| on the {HT['images']} photos, top {HT['k']} per image | `hard` | `texl` |"),
    ("7: texl model detections", f"Where its {CX['detections']} detections above 0.3 land"),
    ("7: texl model detections, table", f"| `texl` model, {CX['detections']} detections above 0.3 |"),
    ("7: the whole gain", f"The whole gain was {HT['paired']['agnostic_mAP_difference']:.4f}."),
    ("7: renders in the plan's sim check", f"class-agnostic mAP on {N_TST} renders each (`texture_shift.py --regimes hard table texl`"),
    ("table position: plane fitted on", f"labelled boxes of {first_n(T['plane_fitted_on']):,} training images"),
    ("walkthrough: where the measured drop is", f"the measured drop over {N_TS} is in step 7 (`runs/texture_shift.json`)"),
    ("5: when the tracked latency run was taken", f"Measured {O['measured'].split()[0]}, 1-minute load {load1m}, no other Python process, `nice -n 10`."),
    ("5 finding 5: when the discarded run was taken", "Step 5 first ran unattended at {1} on {0}, immediately after the {2}-minute ablation".format(
        *HOT["measured"].split()[:2], re.search(r"after (\d+) min", HOT["measured"]).group(1))),
    ("limits: the discarded run", "the first latency run, taken right after a {}-min training, was".format(
        re.search(r"after (\d+) min", HOT["measured"]).group(1))),
]:
    check(f"RESULTS {name}", want in RES, want)
for s in WT["scenes"]:
    seen = lambda v: (f"{len({d['object'] for d in s[v]['found'] if d['object'] >= 0})} of {len(s['objects'])}, "  # noqa: E731
                      f"{sum(d['object'] < 0 for d in s[v]['found'])}")
    want = f"| {s['val_index']} | {seen('plain')} | {seen('painted')} |"
    check(f"RESULTS walkthrough picture {s['val_index']}: found and false peaks", want in RES, want)

print("docs/RESULTS.md statements corrected on 2026-12-24, each built from its source")
_o, _h, _ab = load("onnx.json")["latency_ms"], load("onnx_after_ablation.json")["latency_ms"], load("ablation.json")
_slow = sorted(round(100 * (_h[k] / _o[k] - 1)) for k in ("onnxrt_8t", "torch_eager_8t"))
_rec = (_ab["easy/photo"]["cross"]["mAP"] - _ab["easy/none"]["cross"]["mAP"]) / (_ab["hard/none"]["mAP"] - _ab["easy/none"]["cross"]["mAP"])
check("RESULTS AP harness case count", RES.count(f"({n_ap} paper-derived cases") == 2 and "15 paper-derived" not in RES, n_ap)
check("RESULTS discarded latency run: how much slower", f"was {_slow[0]}–{_slow[1]} % slower on 8 threads and discarded (both files kept)" in RES, _slow)
check("RESULTS photometric augmentation recovers about half of the gap", 0.45 <= _rec <= 0.55 and "recovers only about half of the `easy`→`hard` gap" in RES
      and "Photometric augmentation recovers about half of the gap and stops" in RES
      and "recovers a third" not in RES and "only a third" not in RES, round(_rec, 3))
check("RESULTS discarded run file is tracked and named", os.path.exists(os.path.join(HERE, "runs", "onnx_after_ablation.json"))
      and "(kept as `runs/onnx_after_ablation.json`)" in RES and "(that run is not tracked" not in RES)

# training time: train_s of the run file (epochs + the tune-split checks), epoch rates from the training log
def _rates(name):
    with open(os.path.join(HERE, "runs", name), encoding="utf-8") as f:
        return [int(x) for x in re.findall(r"^\s+ep .*?(\d+) img/s", f.read(), re.M)]
_dh, _rh, _rt = load("det_hard_none.json"), _rates("log_hard_none.txt"), _rates("log_texl_none.txt")
_mh = round(_dh["train_s"] / 60)
check("RESULTS hard training time and epoch rates", len(_rh) == _dh["epochs"]
      and f"{_mh} min at {min(_rh)}–{max(_rh)} img/s on 8 threads." in RES and f"gives {_dh['train_s']:,.0f} s for the {_dh['epochs']} epochs" in RES
      and f"directly after a {_mh}-minute training run" in RES and f"taken in-process after {_mh} minutes of training" in RES
      and "34-minute training run" not in RES and "after 34 minutes of training" not in RES, (_mh, min(_rh), max(_rh)))
_slow_ep = [i + 1 for i, r in enumerate(_rt) if r == min(_rt)]
_rest = [r for r in _rt if r != min(_rt)]
_epoch_s = lambda rs: sum(fit_t / r for r in rs)  # noqa: E731
_pace = _epoch_s(_rest) * len(_rt) / len(_rest) + DT["train_s"] - _epoch_s(_rt)   # every epoch at the pace of the rest, plus the checks
check("RESULTS texl run time: clock, the two slow epochs, pace of the rest", len(_rt) == DT["epochs"]
      and (f"One run is about {_pace / 60:.0f} minutes of compute: the `texl` run took {DT['train_s']:,.0f} s by the clock ({DT['train_s'] / 60:.0f} min), "
           f"with epochs {_slow_ep[0]} and {_slow_ep[1]} at {min(_rt)} img/s against {min(_rest)}–{max(_rest)} img/s for the other {len(_rest)}, "
           f"and at the pace of those {len(_rest)} it is about {round(_pace, -1):,.0f} s.") in RES
      and "One run is about 64 minutes" not in RES, (round(_pace), _slow_ep))

# docs/RESULTS.md statements that restate a number from the code, scene.xml or a run file (2026-12-27)
def _src(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def said(name, want):
    check(f"RESULTS {name}", want in RES, want)


_gen, _scene = _src("gen_dataset.py"), _src("scene.xml")
_sep = f"{C.MIN_SEP:.3f}"
_ty, _tz = (abs(float(v)) for v in re.search(r'name="tilt" pos="0 (\S+) (\S+)"', _scene).groups())
_half = float(re.search(r'name="table" type="plane" size="(\S+) ', _scene).group(1))
_elev, _dist = math.degrees(math.atan2(_tz, _ty)), math.hypot(_ty, _tz)
_reach = _tz / math.tan(math.radians(_elev - C.FOVY_DEG / 2))      # where the top frame ray meets the ground, from the camera
said("camera row top", f"| `top` | {C.TOP_CAM_HEIGHT} m directly overhead |")
said("camera row tilt", f"| `tilt` | {_elev:.0f}° elevation, {_dist:.2f} m out |")
said("table plane row", f"| table plane | z = 0, half-size {_half} m |")
said("table plane reason", f"The table plane is {_half} m, not 0.5 m, because the tilted camera's top frame ray only meets the ground {_reach:.2f} m out.")
_sizes = [float(v) for pair in re.findall(r"\b(?:hx|hz|r) = rng\.uniform\((0\.\d+), (0\.\d+)\)\n",
                                          _gen[_gen.index("def sample_object"):_gen.index("def sample_positions")]) for v in pair]
_yx = re.search(r"hy = hx \* rng\.uniform\((\S+), (\S+)\)", _gen).groups()
said("object size row", f"| object size | {min(_sizes):.3f}–{max(_sizes):.3f} m half-extent (box y = x × {_yx[0]}–{_yx[1]}) |")
_hz = [float(v) for pair in re.findall(r"hz = rng\.uniform\((0\.\d+), (0\.\d+)\)", _gen[_gen.index("def sample_object"):_gen.index("def sample_positions")]) for v in pair]
said("object heights", f"one plane height stands for objects {2000 * min(_hz):.0f} to {2000 * max(_hz):.0f} mm tall")
_kmin = int(re.search(r"k = int\(rng\.integers\((\d), C\.N_SLOTS \+ 1\)\)", _gen).group(1))
said("yaw fold", f"**Box yaw is sampled in [0°, {360 // C.YAW_FOLD}°)**")
said("yaw fold, modulo", f"observable modulo {360 // C.YAW_FOLD}°.")
said("separation and elevation, limitation", f"That is what a {_elev:.0f}° elevation and a {_sep} m minimum separation produce.")
said("separation and elevation, n = 53", f"a {_elev:.0f}° elevation and a {_sep} m minimum separation simply do not produce much occlusion")
said("separation, NMS", f"`MIN_SEP` = {_sep} m guarantees")

# AP metric: the closed forms behind the hand-computed cases, and the harness's own end-to-end run
said("AP case 1 of 2 found", f"**{51 / 101:.4f}** | not 0.5 — 51 of the 101 recall levels are reachable, so it is 51/101 |")
_shift4 = load("sanity_ap.json")["shift"]["4"]
said("4 px shift", f"a uniform 4 px error leaves AP50 at {_shift4['AP50']:.3f} while mAP has already fallen to {_shift4['mAP']:.3f}")

# detector: heatmap grid, bias, radius, stride
_bias = float(re.search(r"hm\.bias\.data\.fill_\((-[\d.]+)\)", _src("detector.py")).group(1))
_cells, _n_img = (192 // 4) ** 2, load("sanity_ap.json")["n_img"]
said("heatmap bias", f"**The heatmap bias starts at −{-_bias}** (p = {1 / (1 + math.exp(-_bias)):.2f}). "
     f"{100 * (1 - load('sanity_ap.json')['n_obj'] / _n_img / _cells):.1f}% of the {_cells} cells in a target map are zeros.")
_c = 28 // 4
_r_small = (4 * _c - math.sqrt(16 * _c ** 2 - 16 * 0.3 * _c ** 2)) / 8                                       # 4 r^2 - 4 c r + 0.3 c^2 = 0
_b3 = 1.4 * 2 * _c
_r_large = (-_b3 + math.sqrt(_b3 ** 2 + 4 * 2.8 * 0.3 * _c ** 2)) / 2                                        # as CornerNet writes it
said("gaussian radius, smaller root", f"a 28 px object is {_c} cells across and the smaller root gives r = {_r_small:.2f},")
said("gaussian radius, larger root", f"The larger root gives r = {_r_large:.2f}.")
said("parameters", f"{dh['params']:,} parameters. Trained on 10,500 images")
_p53 = dh["vis_recall"]["0.0-0.5"]
said("recall on 53 objects", f"{_p53:.3f} on 53 samples carries about ±{math.sqrt(_p53 * (1 - _p53) / 53):.2f} at one sigma")
said("quantised centres", f"centres quantise to 4 px cells, which is {400 / 25:.0f}% of a 25 px object and {400 / 43:.0f}% of a 43 px one")

# ablation: cost, training budget, photometric cells
_e, _dE = ab["easy/none"], load("det_easy_none.json")
_total = re.search(r"total ([\d.]+) min", _src(os.path.join("runs", "log_ablation.txt"))).group(1)
said("ablation total time", f"{_total} minutes total, eight cells, serial, 8 threads.")
said("ablation cost", f"**Cost.** {_total} min for eight cells.")
said("ablation time before the first latency run", f"immediately after the {float(_total):.0f}-minute ablation")
said("ablation time in hours", f"had just finished {float(_total) / 60:.1f} hours ({float(_total):.0f} min) at sustained 8-thread load")
said("ablation finding 6", f"saw {100 * (_dE['n_fit'] / _e['n_fit'] - 1):.0f}% more images and {100 * (_dE['epochs'] / _e['epochs'] - 1):.0f}% more epochs "
     f"than the ablation cell and gained +{_dE['mAP'] - _e['mAP']:.3f} on `easy` — and **+{_dE['cross']['mAP'] - _e['cross']['mAP']:.3f}** on `hard`, "
     f"from {_e['cross']['mAP']:.3f} to {_dE['cross']['mAP']:.3f}")
said("full-budget models", f"the full-budget step 3 models ({_dE['n_fit'] // 1000} {_dE['n_fit'] % 1000} images, {_dE['epochs']}–{dh['epochs']} epochs)")
_thr = [ab[f"{r}/none"]["train_s"] / ab[f"{r}/photo"]["train_s"] for r in ("easy", "hard")]
said("photometric throughput", f"run at ~{5 * round(100 * sum(_thr) / 2 / 5)}% of the throughput of the others ({ab['easy/photo']['train_s']:.0f} s vs {_e['train_s']:.0f} s)")

# step 5 findings (runs/onnx.json)
_oj = load("onnx.json")
_l, _d = _oj["latency_ms"], _oj["decode_ms"]
_dec = 100 * _d / (_d + _l["onnxrt_8t"])
said("runtime gain", f"**1. The runtime is worth {_l['torch_eager_8t'] / _l['onnxrt_8t']:.1f}× at 8 threads — and {_l['torch_eager_1t'] / _l['onnxrt_1t']:.1f}× at one.**")
said("model size ratio", f"This one is {_oj['params'] / 27000:.0f}× larger with a 48×48×7 output at stride 4")
said("thread knee", f"ORT: {_l['onnxrt_1t']:.2f} → {_l['onnxrt_4t']:.2f} → {_l['onnxrt_8t']:.2f} ms for 1 → 4 → 8 threads. "
     f"{_l['onnxrt_1t'] / _l['onnxrt_4t']:.1f}× from the first four, {100 * (1 - _l['onnxrt_8t'] / _l['onnxrt_4t']):.0f}% from the next four.")
said("one core against classical", f"a node given 1 core is {(_l['onnxrt_1t'] + _d) / _oj['classical_ms']:.1f}× slower than the classical pipeline")
said("decode share", f"**3. Decode is {_dec:.0f}% of the end-to-end latency at the best setting.** {_d:.2f} ms against {_l['onnxrt_8t']:.2f} ms of model.")
said("detector against classical", f"{_l['onnxrt_8t'] + _d:.2f} ms vs {_oj['classical_ms']:.2f} ms end to end, with mAP {dh['mAP']:.2f} vs {bhh['bgsub+ws']['mAP']:.2f}.")

# real photos: an ignored label is stored once per class (box, cylinder), so ignored_entries counts it twice
_rh = load("real_hope.json")
_n_scored = sum(_rh["objects"].values())
said("photo objects", f"{_rh['objects']['box']} boxes and {_rh['objects']['cylinder']} cans scored, "
     f"{(_n_scored + _rh['ignored_entries'] / 2) / _rh['images']:.1f} objects per image counting ignored ones (sim: {_kmin}–{C.N_SLOTS}).")
_ci = _rh["models"]["det_hard_none.pt"]["ci95_agnostic_mAP_minus_chance_by_scene"]
said("hard on photos, interval", f"puts the difference between {_ci[0]:.4f} and {_ci[1]:.4f} (95 %)")

# docs/RESULTS.md step 7 + README: the second texl training seed (real_hope_texl_s1.json, det_texl_s1.json)
r1, d1s = load("real_hope_texl_s1.json"), load("det_texl_s1.json")
m1, p1 = r1["models"]["det_texl_s1.pt"], r1["paired"]
check("seed 1: hard row equals real_hope.json", r1["models"]["det_hard_none.pt"] == hh)
check("seed 1: same settings as seed 0 but the seed", d1s["seed"] == 1 and DT["seed"] == 0 and r1["images"] == rt["images"] and r1["k"] == rt["k"]
      and all(d1s[k] == DT[k] for k in ("regime", "aug", "epochs", "width", "backbone", "n_fit", "params")))
check("seed 1: verdict follows the rule", (p1["ci95_by_scene"][0] > 0) == ("By the rule above the gain is repeated" in text2b)
      and p1["minuend"] == "det_texl_s1.pt" and p1["subtrahend"] == "det_hard_none.pt", p1)
for row in (f"| on the {r1['images']} photos, top {r1['k']} per image | `hard` | `texl` seed 0 | `texl` seed 1 |",
            f"| mAP@[.5:.95], per class, by seed | {mh['mAP']:.4f} | {mt['mAP']:.4f} | {m1['mAP']:.4f} |",
            f"| class-agnostic mAP, by seed | {mh['agnostic_mAP']:.4f} | {mt['agnostic_mAP']:.4f} | {m1['agnostic_mAP']:.4f} |",
            f"| minus `hard`, same draws, 95 % by scene | | +{pr['agnostic_mAP_difference']:.4f} ({ci(pr['ci95_by_scene'])}) | "
            f"+{p1['agnostic_mAP_difference']:.4f} ({ci(p1['ci95_by_scene'])}) |",
            f"| recall@0.5 box / cylinder, by seed | {mh['recall50_box']:.3f} / {mh['recall50_cylinder']:.3f} | "
            f"{mt['recall50_box']:.3f} / {mt['recall50_cylinder']:.3f} | {m1['recall50_box']:.3f} / {m1['recall50_cylinder']:.3f} |",
            f"| mAP on its own sim val images (`texl/val`) | | {DT['mAP']:.4f} | {d1s['mAP']:.4f} |"):
    check(f"seed 1 row: {row[:45]}", row in LINES, row)
for name, want in (
    ("seed 1: verdict numbers", f"`texl` seed 1 minus `hard` is +{p1['agnostic_mAP_difference']:.4f} ({ci(p1['ci95_by_scene'])} at 95 %) on the same scene draws"),
    ("seed 1: all epochs", f"all {d1s['epochs']} epochs, scored once"),
    ("seed 1: seed difference", f"The two seeds differ by {m1['agnostic_mAP'] - mt['agnostic_mAP']:.4f} in class-agnostic mAP "
                                f"({mt['agnostic_mAP']:.4f} and {m1['agnostic_mAP']:.4f})"),
    ("seed 1: not usable", f"{m1['agnostic_mAP']:.4f} on the photos against {d1s['agnostic_mAP']:.4f} class-agnostic on its own sim val images"),
    ("seed 1: README sentence", f"A second training seed repeats the gain ({m1['agnostic_mAP']:.4f}; minus `hard` +{p1['agnostic_mAP_difference']:.4f}, "
                                f"{ci(p1['ci95_by_scene'])})."),
):
    check(name, want in text2b, want)
# docs/RESULTS.md step 7 + README: the control, regime `table` (real_hope_table*.json, det_table_none.json, texture_shift_table_table.json)
ra, rb, dt_, sx = (load(f) for f in ("real_hope_table.json", "real_hope_table_hard.json", "det_table_none.json", "texture_shift_table_table.json"))
mb, pa, pb = ra["models"]["det_table_none.pt"], ra["paired"], rb["paired"]
check("control: hard and texl rows repeat their own files", rb["models"]["det_hard_none.pt"] == hh and ra["models"]["det_texl_none.pt"] == mt
      and rb["models"]["det_table_none.pt"] == mb)
check("control: same settings as texl seed 0 but the regime", dt_["regime"] == "table" and len(dt_["history"]) == len(DT["history"])
      and all(dt_[k] == DT[k] for k in ("aug", "epochs", "width", "backbone", "n_fit", "params", "seed")))
check("control: pairs are the planned ones", [p[k] for p in (pa, pb) for k in ("minuend", "subtrahend", "draws")]
      == ["det_texl_none.pt", "det_table_none.pt", 500, "det_table_none.pt", "det_hard_none.pt", 500])
la, ha = pa["ci95_by_scene"]
check("control: verdict follows the pass rule", (la > 0 or ha < 0) == ("It passed its rule" in text2b) and la > 0, pa)
check("control: table minus hard contains 0", pb["ci95_by_scene"][0] < 0 < pb["ci95_by_scene"][1], pb)
for row in (f"| mAP@[.5:.95], per class, control | {mh['mAP']:.4f} | {mb['mAP']:.4f} | {mt['mAP']:.4f} |",
            f"| class-agnostic mAP, control | {mh['agnostic_mAP']:.4f} | {mb['agnostic_mAP']:.4f} | {mt['agnostic_mAP']:.4f} |",
            f"| recall@0.5 box / cylinder, control | " + " | ".join(f"{m['recall50_box']:.3f} / {m['recall50_cylinder']:.3f}" for m in (mh, mb, mt)) + " |"):
    check(f"control row: {row[:45]}", row in LINES, row)
da, db, sr = f"+{pa['agnostic_mAP_difference']:.4f}", f"+{pb['agnostic_mAP_difference']:.4f}", sx["regimes"]
for name, want in (
    ("control: texl minus table", f"`texl` minus `table`: {da} ({ci(pa['ci95_by_scene'])} at 95 %, same scene draws)"),
    ("control: table minus hard", f"`table` minus `hard`: {db} ({ci(pb['ci95_by_scene'])})"),
    ("control: sim renders", f"scores {sr['hard']['agnostic_mAP']:.4f} on `hard` renders and {sr['table']['agnostic_mAP']:.4f} on `table` renders, "
                             f"but {sr['texl']['agnostic_mAP']:.4f} on `texl` renders"),
    ("control: README sentence", f"alone show no gain ({db}, {ci(pb['ci95_by_scene'])}); labels on the objects add "
                                 f"{da} on top ({ci(pa['ci95_by_scene'])}). That is one training seed per regime, on the photos that "
                                 "chose the texture: a lead, not a confirmed cause."),
):
    check(name, want in text2b, want)

print("docs/RESULTS.md numbers no check read (sweep of 2026-12-28)")
_pct = lambda k: f"{100 * (_h[k] / _o[k] - 1):.0f}"   # noqa: E731
said("discarded run, every thread count", f"{_pct('onnxrt_8t')} and {_pct('torch_eager_8t')} % on 8 threads, {_pct('onnxrt_4t')} and {_pct('torch_eager_4t')} % on 4, "
     f"{_pct('onnxrt_1t')} and {_pct('torch_eager_1t')} % on one (ONNX Runtime and eager)")
_c0, _c1 = base["bgsub+ws"]["ms_per_img"], onnx["classical_ms"]
said("classical against step 2b", f"against step 2b it was {100 * (_c1 / _c0 - 1):.0f}% slower ({_c0:.2f} → {_c1:.2f} ms)")
_gain, _gap = _ab["easy/photo"]["cross"]["mAP"] - _ab["easy/none"]["cross"]["mAP"], _ab["hard/none"]["mAP"] - _ab["easy/none"]["cross"]["mAP"]
said("correction of 2026-12-24", f"the AP harness has {n_ap} paper-derived cases, not 15; the discarded run was {_slow[0]} % and {_slow[1]} % slower than the idle one, "
     f"which is the same pair as \"{100 * (1 - _o['onnxrt_8t'] / _h['onnxrt_8t']):.0f} % and {100 * (1 - _o['torch_eager_8t'] / _h['torch_eager_8t']):.0f} % faster\" "
     f"read the other way; photometric augmentation recovers about half of the gap, {_gain:.3f} of {_gap:.3f} mAP")
_got = {m[0].strip(): float(m[1]) for m in re.findall(r"^  ok    (.+?)\s+got (\S+)", out, re.M)}
for name, want in (
    ("AP case: late false positive", f"| 1 gt, 1 hit, then 1 false positive | **{_got['fp after full recall']:.3f}** |"),
    ("AP case: early false positive", f"| the same FP placed *before* the hit | **{_got['fp before the hit']:.3f}** |"),
    ("AP case: one of two", f"| 1 of 2 objects found, no FPs | **{_got['1 of 2 found']:.4f}** |"),
    ("AP case: duplicate", f"({_got['duplicate outranking a later tp']:.3f} vs {_got['same two hits, no duplicate']:.3f})"),
    ("AP case: ignore", f"scoring **{_got['ignored gt: det on it is neither hit nor miss']:.3f} with ignore and "
                        f"{_got['same data with the gt deleted instead']:.3f} with deletion**"),
):
    said(name, want)
_img = int(re.search(r'"--img-size", type=int, default=(\d+)', _gen).group(1))
_med = float(re.search(r"median ([\d.]+) px, p5", RES).group(1))
said("image size", f"| image | {_img} × {_img} RGB |")
said("object size at 128 px", f"**{_img} px, not 128.** Objects median ≈ {_med:.0f} px on a side. At 128 px they would be ≈ {_med * 128 / _img:.0f} px")
_ntex = re.search(r"^N_TEX = (\d+)", _gen, re.M).group(1)
said("label textures", f"the {_ntex} label textures are one fixed bank")
said("control plan: settings", f"settings exactly as `det_texl_none` (12,000 images, {dt_['epochs']} epochs, batch 32, 2.5e-3, width {dt_['width']}, no augmentation, seed {dt_['seed']})")
said("control: all epochs", f"textures, with this seed.** Trained once, all {dt_['epochs']} epochs, scored once.")
said("control plan: scoring", f"Measure once on the {ra['images']} photos, top {ra['k']}, {pa['draws']} scene draws")
said("control: still not usable", f"without the table textures. {mt['agnostic_mAP']:.4f} is still not a usable detector")
said("closing summary: parameters", f"{dh['params'] / 1000:.0f}k-parameter anchor-free heatmap detector")

# step 1 table, class balance, box sizes and re-render count: recounted from the label files (data/ is not in the repo)
if all(os.path.exists(os.path.join(HERE, "data", *x.split("/")) + "_boxes.npy") for x in ("hard/train", "hard/val", "easy/train", "easy/val")):
    import numpy as np  # noqa: E402
    _worst, _rows = 0.0, [[c.strip() for c in l.strip().strip("|").split("|")] for l in LINES if l.startswith("| `")]
    for _name, _n in (("hard/train", 12000), ("hard/val", 2000), ("easy/train", 12000), ("easy/val", 2000)):
        _b = np.load(os.path.join(HERE, "data", *_name.split("/")) + "_boxes.npy")
        _v = _b[:, 6]
        _w = [f"`{_name}`", f"{_n}", f"{len(_b)}", f"{len(_b) / _n:.2f}", f"{100 * (_v < 0.9).mean():.1f}%", f"{100 * (_v < 0.5).mean():.1f}%"]
        check(f"RESULTS step 1 row {_name}, recounted", any(r[:4] + r[5:7] == _w for r in _rows), _w)
        _share = [100 * (_b[:, 1] == k).mean() for k in range(3)]
        _worst = max(_worst, max(abs(x - 100 / 3) for x in _share))
        if _name == "hard/val":
            said("boxes in hard/val", f"boxes are {_share[0]:.1f} % of `hard/val`)")
        if _name == "hard/train":
            _p = np.percentile(np.sqrt((_b[:, 4] - _b[:, 2]) * (_b[:, 5] - _b[:, 3])), [50, 5, 95])
            said("box size", f"median {_p[0]:.1f} px, p5 {_p[1]:.1f}, p95 {_p[2]:.1f}")
            _solo = 0
            for _g in np.split(_b, np.flatnonzero(np.diff(_b[:, 0])) + 1):
                _x0, _y0, _x1, _y1 = _g[:, 2:6].T
                _hit = (_x0[:, None] < _x1) & (_x0 < _x1[:, None]) & (_y0[:, None] < _y1) & (_y0 < _y1[:, None])
                _solo += int((_hit.sum(1) > 1).sum())      # every box meets itself
            _r, _all = _solo / _n, len(_b) / _n
            said("re-renders, first mention", f"cuts the second pass to {_r:.2f} renders per scene instead of {_all:.2f}")
            said("re-renders", f"solo re-render per object: {_all:.2f} per image. Skipping objects whose visible box intersects no other visible box brought that "
                 f"to {_r:.2f} — {100 * (1 - _r / _all):.0f}% of the second-pass renders removed")
    said("class balance", f"Each class is within {math.ceil(10 * _worst) / 10:.1f} percentage points of one third in every split")
else:
    print("  skip  step 1 recount: data/ is not here")

print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all passed'}")
raise SystemExit(1 if FAILED else 0)
