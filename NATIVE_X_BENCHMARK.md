# Higher-accuracy current-view recheck: YOLO26x

The Everyday live detector remains YOLO26s (0.35). The optional current-image or paused-frame recheck upgrades the previous YOLO26l (0.45) to YOLO26x (0.45). It does not replace, merge, or silently correct the original scene detections. In Streamlit use **Higher-accuracy image recheck → Recheck with larger model**; in the desktop window press **P**, then **D**, then **P** to resume. It may download a larger weight (about 115 MiB) on first use. Actual Mac inference speed has not been measured.

## Selection and test protocol

On the already-used 166-photo development set from the prior larger-model benchmark (466 reference boxes), we compared native S/L/X thresholds and optional multi-model supplementation. L at .45 matched 331 references; X at .45 matched 356, with precision proxy .653 vs .644 and F1 proxy .704 vs .676. Multi-model supplementation did not justify its extra inference for this use; the simpler X at .45 was frozen before new model predictions. No score threshold or model was changed using the independent test.

Source-only independent sampling used official Objects365 v1 validation patches 1, 2, 3, 7 and 9, separate original archives from documented past tests. Available prior image IDs, SHA-256 hashes and perceptual duplicate indexes were excluded (not all historical image pixels were retained, so complete cross-study perceptual exclusion cannot be claimed). Source annotations were capped deterministically at one reference per assessed class and five classes per image, prioritizing the sampling category, **before inference** to limit the dominance of crowded classes. All 993 selected source boxes were visually audited; 541 ambiguous, wrong, partial, severely blurred or nonphysical reference boxes were excluded. Unsampled source annotations remain in the manifest and are ignored for same-label unmatched overlap; they are not counted as verified references. A separate 17-image control set was visually screened for visible assessed-label absence. The final test has 216 positive scenes, 452 audited references, 52 represented source categories and 17 controls. It is a curated source-reference evaluation, not exhaustive ground-truth precision or full 365-class accuracy. Model pretraining overlap is unknown.

## Independent results (233 photos)

| Model, threshold | Matched / 452 | Recall on audited references | Unmatched proxy | Precision proxy | F1 proxy | Categories matched | Negative-hit images | Warm cloud CPU median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast S, .35 | 333 | 73.67% | 427 | 43.82% | 54.95% | 40 | 0 / 17 | 0.119 s |
| Previous L, .45 | 339 | 75.00% | 369 | 47.88% | 58.45% | 42 | 0 / 17 | 0.329 s |
| Candidate X, .45 | 357 | 78.98% | 366 | 49.38% | 60.77% | 43 | 0 / 17 | 0.586 s |

X gained 24 reference matches and lost 6 (net +18, +5.31% relative to L). All eleven frozen gate checks passed. All changed reference boxes were visually reviewed; gains include tablet, scissors, stapler, tissue, cup and bowl, while some furniture and laptop matches were lost. The independent sampled unmatched audit included 36 predictions per large model: L had 19 plausible visible objects/imprecise boxes, 1 clearly wrong, and 16 ambiguous/small; X had 14 plausible, 2 clearly wrong, and 20 ambiguous/small. The unmatched proxy is **not** a measured true false-positive count, and the audit sample cannot establish true precision. X does not solve all object categories; for example, the fresh test had no eraser references, and a tablet or phone can still be confused. An X prediction calling a kitchen counter a desk is one remaining clear error. No category is guaranteed.

A pre-score vocabulary inspection found two source spelling aliases (trash bin/can and tape measure/ruler) and three broader/non-exact source classes (other balls, wallet/purse, soap). The original frozen exact-name gate was retained and passed. A separate sensitivity check applying only spelling aliases and excluding unsupported exact source classes also passed, with L 350/448 and X 368/448; it did not determine eligibility or tune the model. Both results are included.

## Reproduce

Obtain the official [Objects365 dataset](https://www.objects365.org/) v1 validation archive files `patch1.tar.gz`, `patch2.tar.gz`, `patch3.tar.gz`, `patch7.tar.gz`, `patch9.tar.gz` in a local metadata directory's `patches/` subdirectory, following the [Ultralytics Objects365 dataset documentation](https://docs.ultralytics.com/datasets/detect/objects365/). Source annotations: Objects365 Consortium, CC BY 4.0. The original photographs are not redistributed. Install the repository requirements, then run:

```sh
python benchmark_native_x.py --metadata /path/to/metadata
```

The script verifies all evaluated original image hashes and official model weight hashes, runs real CPU inference at the fixed thresholds, scores the frozen source sample, and writes results locally under ignored `runs/native_x_benchmark/`. Source manifests, selection policy, gate, aggregate results and the visual audit summary are in `native_x_results/`. The compact published manifest records the original frozen manifest SHA and preserves its data. Wall-clock model timing varies with hardware; these are inference timings, not physical Mac camera FPS.

## Application regression checks

The public benchmark entrypoint was run end to end against the original official archives: every count-based result and both sets of gate checks reproduced exactly (median X CPU inference in the second run was 0.558 s). All 40 unit tests passed. A real Streamlit AppTest with an independent source image (scissors) ran the fast detector once and the X recheck once; the original count/detail tables and metrics remained identical. A six-frame local video replay with actual models and mocked GUI commands produced byte-identical native CSVs with and without the paused X recheck, six S inferences and one X inference, the review window closed on resume, and both final black frames had zero detections. The GUI and physical webcam have not been tested on the user's Mac.
