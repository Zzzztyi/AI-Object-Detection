# Optional contrastive deep target search

Everyday mode continues to use the fast pretrained Objects365-S scene detector. Ordinary target search retains exact scene matches and optional YOLOE-S text candidates. The larger native X recheck introduced earlier remains independent.

This feature is an **opt-in empty-result check**, not another detector running on every video frame. If ordinary search has no candidate after a successful text check, the larger YOLOE-26x text-prompt model compares the requested object against a fixed set of visually related alternatives at 0.40. For instance, the model must distinguish a key from metal hooks, scissors, screwdrivers and padlocks. Only boxes labelled with the exact requested target are returned as separate, unconfirmed deep candidates. Successful ordinary results are unchanged, and no new detections are inserted into the main scene, counts or CSV. Unsupported exact-name queries and descriptive phrases retain ordinary search rather than silently broadening the prompt.

## Development and independent holdout

An earlier single-target X rescue improved recall on its independent set but produced one new false key match on a metal wall hook. It was not released. We used that now-known evaluation with two earlier development cohorts to compare fixed query-versus-confuser competition and same-box agreement; this is development data only. Across those three known cohorts (619 photos, 441 audited reference boxes, 282 verified target-absent queries), one-pass competition yielded 238/441 versus 184/441 for ordinary search, no lost matches, and 4/282 target-absent hits unchanged. The two-pass agreement gave the same results, so the simpler single competition pass was frozen for a distinct evaluation, with no threshold retuning.

The independent source-only sample used original available Objects365 v1/v2 validation photos selected from the local archive collection. Those archives had been used in unrelated earlier experiments and development; this is an unseen-photo holdout, not a claim of archive or pretraining novelty. Before inference, exact IDs, hashes and known perceptual hashes were excluded against earlier manifests, and all source boxes and related target-absent scenes were visually reviewed. A second prospectively selected source-only stratum was added before viewing any draft or inference because the initial annotation count was insufficient for the predeclared minimum. The combined frozen sample contains 217 distinct photos, 157 audited references in 12 positive object types, and 85 visually verified target-absent queries, including nine key-absent controls. All photos are hash-verifiable from the source archive; raw imagery and model weights are not redistributed.

| Metric | Ordinary target check | Optional competition rescue |
|---|---:|---:|
| One-to-one matched source boxes (IoU ≥ 0.50) | 80/157 | 100/157 |
| Reference recall | 51.0% | 63.7% |
| Unmatched candidate boxes | 28 | 34 |
| Precision proxy | 74.1% | 74.6% |
| F1 proxy | 60.4% | 68.7% |
| Target-absent queries with predictions | 3/85 | 3/85 |

Net gain: 20 references (+25% relative), zero ordinary matches lost. The rescue also found five reference matches in three target types beyond either ordinary search or the already-released independent native X review. Nine key-absent controls remained empty. It was triggered for 136 of 217 queries, only after ordinary search had returned no target candidate.

| Target | References | Ordinary | With optional rescue |
|---|---:|---:|---:|
| Calculator | 5 | 2 | 5 |
| Computer mouse | 19 | 14 | 14 |
| Eyeglasses | 12 | 10 | 11 |
| Globe | 11 | 8 | 9 |
| Headphones | 13 | 5 | 8 |
| Mobile phone | 11 | 8 | 8 |
| Pen or pencil | 14 | 7 | 9 |
| Remote control | 20 | 8 | 11 |
| Stapler | 8 | 0 | 2 |
| Tablet | 11 | 0 | 3 |
| Toothbrush | 23 | 9 | 11 |
| Wristwatch | 10 | 9 | 9 |

All 15 frozen numerical criteria passed. All 26 additional candidate boxes were visually reviewed: 20 clearly correct source matches; one clearly wrong (pump dispenser as toothbrush), one ambiguous device, and four poorly localized visible targets. This met the separate conservative visual audit criterion (20/26 = 76.9% clearly correct, at most three wrong), including no additional hit on verified negative queries. Unmatched boxes are not equivalent to exhaustively annotated physical false positives. The reported metric is a source-reference precision **proxy**, not a global accuracy or confidence guarantee. Some ordinary false matches persist; this method does not replace or correct them.

The fixed contrastive vocabulary covers 16 exact everyday object names; four (comb, eraser, key and pencil case) had no independently valid positive reference in this final new sample. Their search quality is not established by this evaluation. There is no claim of recognizing every daily object, verifying color/attributes, or solving the previously reported comb/eraser/key misses. Ordinary text search still accepts short English phrases, including names outside the supported deep vocabulary.

The additional warm X CPU pass took a median 0.823 s on this cloud machine for the empty-query cases. This is not physical Mac webcam FPS. If model loading or inference fails, the independent deep result is unavailable and the normal scene remains displayed.

## Usage

- Web dashboard, Everyday mode: open **Find an object in this image**, enable the ordinary text-prompt check and **Search more deeply only if ordinary target search is empty**. Exact supported names include calculator, computer mouse, eraser, eyeglasses, globe, hair comb, headphones, key, mobile phone, pen or pencil, pencil case, remote control, stapler, tablet, toothbrush, wristwatch. Common Chinese names such as `计算器`, `地球仪` and `钥匙` also map to the same exact object names.
- Live application: `python webcam_live.py --find "计算器" --deep-search` in Everyday mode. Pause with P and press F for the optional check; deep inference is not run on continuous video frames, and it is skipped if ordinary target search is nonempty. D still offers the separate native larger-model scene review.

## Reproduction

Use original [Objects365](https://www.objects365.org/) source validation archives under applicable dataset terms. Place v1 patch1,2,3,7,9,15 and v2 patch22,23,29,30,31,42 archive files in `<metadata>/patches`; the actual subset and source paths are frozen in the manifest. Only archives containing selected manifest photos are extracted, and each file is checked against the original SHA-256.

Install the project's pinned dependencies and the optional official Ultralytics CLIP dependency. The larger text-prompt model is the official [YOLOE-26x-seg checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt), SHA-256 `d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639`. It is downloaded only if requested and missing, not part of the repository.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python benchmark_contrast_deep_search.py --metadata /path/to/metadata
```

The implementation runs the actual current native and text target entrypoints, comparing exact frozen counts and metrics. A clean reproduction through the release entrypoints exactly reproduced all frozen count-based results, including every per-category count (repeat warm median 0.807 s). The audit and fixed policy are under `contrast_deep_results/`; no raw photos, private working files or pretrained weights are included.

## Software integration checks

All 44 automated tests passed. Actual Streamlit checks used a previously seen calculator image (including the Chinese query 计算器) and a mouse image: optional deep search recovered an unconfirmed calculator candidate while the ordinary full-scene tables and metrics remained unchanged; no deep pass ran when disabled, when ordinary text checking was disabled, or when ordinary mouse search already had a result. A six-frame recorded-video replay of the same calculator image with two final blank frames exercised P → F → P using the real S, ordinary text and contrastive X models. The export was byte-identical to the headless fast-model replay, deep inference ran exactly once while paused, final blank frames had no stale detections, and the review window closed on resume. Only the GUI was mocked; neither test is a physical Mac camera benchmark.
