# Independent high-detail target check

The optional larger-model check filters the existing YOLO26x review of the current image by **exact native object aliases**, at the fixed 0.45 threshold. It is a separate set of unconfirmed predictions, not a correction of the ordinary target search or the live scene. In Streamlit, select “Also recheck the exact object label with the larger model” in the target-search form. In the live detector with `--find "remote control"`, pause with P and press D; the full independent larger-model scene retains the same target highlight. F still runs the ordinary text check. There is no automatic second pass on every frame. Descriptive phrases such as “black comb” are not reduced to broader native labels.

## Independent evaluation

The development sample (Objects365 v2 validation patch23) comprised 134 audited source photos, 88 reference boxes and 66 target-absent queries. Ordinary scene + text search matched 39/88, versus 48/88 with X exact-label review; unmatched predictions 22 versus 17. The candidate used the same already-released X/.45 profile, chosen before the separate evaluation; adding all X boxes automatically to ordinary search was rejected because it increased unmatched results.

For the new evaluation, source images came from Objects365 v2 validation patches 30 and 42. Source categories and related lookalike classes were sampled before inference, excluding known previously evaluated IDs, file hashes and available perceptual hashes. The archive files had been used for other experiments; this is a photo-disjoint comparison with the development sample, not a claim of dataset novelty or disjointness from model training. All 253 draft positive boxes and 126 negative query photos were visually reviewed before freezing. We excluded 89 ambiguous, obscured, mislabelled, depicted or poorly defined positive references, and 31 negatives with uncertain visible absence. The frozen set has 212 distinct source photos, 164 audited boxes across 16 everyday target types and 95 visibly target-absent queries. Classes are not equally represented. Exact image hashes and source annotation IDs are in the manifest; original photos and model weights are not redistributed.

| Metric | Ordinary S + text | X exact-label review |
|---|---:|---:|
| One-to-one source matches (IoU ≥ 0.50) | 63/164 | 78/164 |
| Reference recall | 38.4% | 47.6% |
| Unmatched predictions | 22 | 17 |
| Precision proxy | 74.1% | 82.1% |
| F1 proxy | 50.6% | 60.2% |
| Visually target-absent queries with predictions | 1/95 | 0/95 |

The independent X review added 22 source matches and lost 7 (net +15, +23.8% relative). This is why the ordinary results remain available separately. Examples:

| Target | References | Ordinary | X |
|---|---:|---:|---:|
| Remote control | 11 | 4 | 9 |
| Pen or pencil | 25 | 8 | 13 |
| Headphones | 10 | 4 | 7 |
| Globe | 20 | 2 | 5 |
| Calculator | 5 | 0 | 2 |
| Eyeglasses | 11 | 10 | 10 |
| Computer mouse | 10 | 10 | 10 |
| Mobile phone | 11 | 7 | 7 |
| Pencil case | 8 | 2 | 1 |
| Tablet | 9 | 4 | 3 |
| Toothbrush | 11 | 7 | 6 |
| Comb | 3 | 0 | 0 |
| Eraser | 2 | 0 | 0 |
| Key | 11 | 0 | 0 |

This is **not** overall camera accuracy or a guarantee that the target is absent when not detected. Source annotations omit some valid visible objects; unmatched predictions are a precision proxy, not an exhaustive physical false-positive count. Of eight new unmatched X boxes, two were clearly wrong (a phone-like graphic and a duplicate toothbrush head), two ambiguous, two plausible unannotated targets and two targets with poor localization. All 22 gained and seven lost source references were visually reviewed. The preset quantitative and manual audit gates passed; no claim of solving comb, eraser or key detection.

The warm X CPU median was 0.478 s/image on the cloud evaluation machine (input preprocessing and inference included). It is not live Mac FPS. The optional review is slower than the fast scene detector. On the same current image the Streamlit target review and full-image review reuse one session-local X result; changing or removing the image clears that result. No photo data or history is recorded by the cache.

## Reproduction

The source dataset is [Objects365](https://www.objects365.org/); download the original v2 validation archives from its official source under its applicable terms, and place `patch30.tar.gz` and `patch42.tar.gz` in `<metadata>/patches`. The source file paths and SHA-256 hashes are frozen in `target_detail_results/manifest.json`.

Install the project dependencies and optional official Ultralytics CLIP dependency. Use the official YOLO26s/YOLO26x Objects365 and YOLOE-26s segmentation weights; see the existing README and benchmark docs for details. With the original images and weights:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python benchmark_target_detail.py --metadata /path/to/metadata
```

The script extracts only the selected images under ignored `runs/`, verifies hashes, runs the actual current exact-label and text target entrypoints, and compares the frozen count-based measurements. The dataset is unchanged by inference. `target_detail_results/` contains the frozen config, complete source manifest, aggregate results and audit decisions, no raw imagery or model weights.

The web integration was checked using actual S, X and text models on audited photo 1943154: three independent remote matches, ordinary tables/results unchanged, same-image full review and target review used one X pass. A descriptive phrase did not silently broaden the target, the new eraser image re-ran X with no stale result, and removing the image cleared the detail cache.

The actual six-frame recorded video replay with `--find "remote control"` (four source-image frames followed by two blank frames) also passed. P→D→P ran exactly one X review containing remote matches; the original CSV was byte-identical to headless fast-mode replay, both final blank frames remained empty, and the review window closed on resume. Only the GUI was mocked; this is a cloud video-file integration check, not physical Mac webcam testing. The software suite passed all 42 tests.

The documented reproduction command was run against the original archives and all frozen count-based results, including per-category counts, gains/losses and proxies, were reproduced exactly. The repeat warm cloud CPU median for X was 0.486 s/image.
