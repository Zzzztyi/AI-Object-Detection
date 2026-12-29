# Optional larger-model recheck

**Historical benchmark:** this page evaluates the original YOLO26l recheck against the fast YOLO26s model. The current optional recheck uses YOLO26x after a separate verified comparison; see [NATIVE_X_BENCHMARK.md](NATIVE_X_BENCHMARK.md). This benchmark script retains its original frozen model pair.

The default Everyday detector remains the fast Objects365-small model at confidence 0.35 and input size 640. The optional current-frame inspection runs the official Objects365-large model at **fixed confidence 0.45** and the same input size. It does not replace live detection, automatically accept alternate labels, or change original scene counts or CSV exports.

In the web interface, open **Higher-accuracy image recheck** after uploading an image or taking a snapshot. In the desktop Everyday detector, press **P** to pause and **D** for the recheck; press P again to resume. If a current-view target was requested, matching detections in the larger-model window are highlighted separately. The larger model loads only when requested. A model's confidence is not a calibrated probability that the object label is correct.

## Frozen independent comparison

The candidate was selected from the existing [development selection](everyday_results/development_selection.csv) (not this holdout). It was previously rejected as a real-time default because of CPU latency; here it is an explicit, slower inspection.

For this evaluation we sampled 192 Objects365 v2 validation photographs from patches 29 and 31, which were not in the documented previous pilots. Random sampling was stratified by source category, with up to eight assessed references per photograph. Source annotation crops and negative scenes were visually audited before inference. Of 736 source references, 270 were excluded due to ambiguity, occlusion, blur, depiction, taxonomy, or other documented issues. The frozen manifest retains the exclusions. Inference was performed on 156 eligible positive photographs and ten visually screened negative photographs, with 466 valid boxes across 45 assessed labels. Exact source hashes were checked against published earlier benchmark manifests; dHash was checked within this sample. Cross-pilot perceptual duplicate checks are limited because older private data were unavailable. Original pretraining overlap is unknown.

Same-label predictions were matched one-to-one at IoU ≥ 0.5, with higher-confidence predictions considered first. Same-label predictions overlapping an excluded reference at IoU ≥ 0.5 were ignored if they did not first match a valid reference. Only the 45 assessed labels count; incomplete source annotations mean unmatched predictions are a **precision proxy**, not exhaustive false positives. This is a custom curated evaluation, not official mAP or proof of accuracy on all 365 classes.

| Frozen comparison | Matched / 466 | Recall | Unmatched proxy | Precision proxy | F1 proxy | Matched categories | Verified-negative images with a hit | Median cloud CPU seconds/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Everyday small, 0.35 | 300 | 64.4% | 245 | 55.0% | 59.3% | 40/45 | 1/10 | 0.073 |
| Larger recheck, 0.45 | 331 | 71.0% | 183 | 64.4% | 67.6% | 40/45 | 2/10 | 0.223 |

The larger model recovered 46 previously unmatched references and lost 15 matches (net +31, or +10.3% relative to the baseline). All ten frozen acceptance checks passed; the gain does not mean every individual detection gets better. The new and lost matched boxes were visually reviewed; gains include examples of glasses, remote controls, headphones, pen/pencil, scissors, toothbrushes and keyboards. A deterministic sample of 36 nonnegative unmatched predictions per model and all predictions in the negative controls were also inspected: some are plausible but omitted source objects or imprecise boxes, while genuine errors remain. In particular, the larger model mislabeled a calculator as a mobile phone and sliced eggplant as banana, and produced an apple prediction in a tomato scene. The small model also mislabeled orange fruit as apple. No threshold was retuned using these holdout results. The negative control set is small; the extra negative-hit image is a real tradeoff, not evidence of better absence detection.

The measured median processing time is about 3× the small model on this particular cloud CPU run; it excludes initial model download/load and is **not Mac webcam FPS**. The recheck is intentionally absent from the continuous video loop.

## Integration checks

The actual Streamlit app was exercised with both pretrained models and a holdout photo. A remote control recovered by the larger model appeared in the separate table, and the two original dataframes and metrics remained unchanged. Changing the image cleared the optional recheck result. A six-frame synthetic video replay (four nonblank frames, two blank) processed all frames and produced byte-identical default CSVs before and after the feature. Using actual video/model inference but mocked OpenCV GUI calls, P→D→P issued exactly one larger-model pass and six native passes, closed the separate window on resume, preserved the original CSV, and returned no stale detections in the two blank frames. The existing actual text-model search was also rechecked: a Chinese phone query returned two evidence rows without changing native dataframes, and a real three-frame replay with mocked GUI calls verified that P→F→D→P runs each optional model once, closes the previous inspection window, and leaves the final blank frame empty. All 35 unit tests passed. These are controlled integration checks, not a physical Mac webcam or GUI benchmark.

## Reproduce

The compact [manifest](high_accuracy_results/manifest.json) contains the original source paths, image SHA-256 hashes, reference coordinates and the pre-inference audit exclusions; it is a compact serialization of the frozen source-only manifest. The pre-inference original manifest SHA-256 was `532a987bd642bfa38053487deefb60d433f61b02a491653bfb14bd7d9e05d8c6`, and the frozen configuration original SHA-256 was `fb2f1583812e1973f0687025d4fad5196f230ce56c4a5de4f2b1fc93c3d7dcf5`. The [frozen configuration](high_accuracy_results/frozen_selection.json), [label map](high_accuracy_results/label_map.json) and [aggregate and per-class result](high_accuracy_results/summary.json) are included. Raw photos, model weights and full predictions are not redistributed.

Obtain the official [Objects365 dataset](https://www.objects365.org/) validation patches 29 and 31, following the [Ultralytics dataset documentation](https://docs.ultralytics.com/datasets/detect/objects365/). Source annotations are attributed to Objects365 (CC BY 4.0). Put the original archive files in `<metadata>/patches/patch29.tar.gz` and `<metadata>/patches/patch31.tar.gz`, install the repository requirements, then run:

    python benchmark_high_accuracy.py --metadata /path/to/objects365

This verifies source image and model hashes, runs both production profiles at fixed thresholds on CPU, and writes output under ignored `runs/high_accuracy_benchmark/`. A separate run of this published benchmark script restored the images from the official archives and reproduced all count-based results and gates exactly. Model files and settings are the official YOLO26s/l Objects365 pretrained assets. Reported results were measured using the repository's Python dependencies (CPU build of PyTorch and cloud OpenCV). Timing changes with hardware.
