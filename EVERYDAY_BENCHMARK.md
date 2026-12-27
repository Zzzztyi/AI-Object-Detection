# Everyday-object recognition: broader evaluation pilot

The default **Everyday** option in the new shared runtime uses the official Ultralytics YOLO26s Objects365 pretrained detector (365 named categories), at confidence 0.35 and 640-pixel inference size. The COCO YOLO11n, original open-vocabulary YOLOE, focused desk and precision-first desk modes are still available. The 365-category vocabulary is a capability of the pretrained model, not a claim of verified detection accuracy for every category.

## Dataset and limitations

We sampled 298 decoded photographs from the locally available official Objects365 v2 **validation** archives, using disjoint patch groups (development: 22, 23, 27, 30; holdout: 28, 34, 36, 42). We excluded previous pilot image IDs. Exact SHA-256 and perceptual dHash checks found no cross-split or previous-pilot matches at the tested threshold. We selected photos containing at least one sufficiently large, unobstructed target annotation, reviewed contact sheets before inference, and excluded 40 photos with gross taxonomy, reflection, depiction or annotation ambiguity. Desk and dining table map to table; television and monitor map to screen; ordinary and tinted eyewear map to glasses. The final pilot contains 127 development photos (532 boxes) and 131 holdout photos (534 boxes), with 31 assessed labels.

This is a custom, small, curated pilot, **not official Objects365 mAP**, and unknown overlap with large models' original pretraining corpora cannot be ruled out. Some objects are unannotated or their boxes incomplete; unmatched predictions are therefore counted as a conservative **precision proxy**, not definitive false positives. Same-class boxes are matched once at IoU ≥ 0.5. Predictions outside the 31 assessed labels are not scored. Results do not measure general 365-class accuracy. The published numerical results include difficult scenes, not only isolated products.

## Selection and holdout

![Precision proxy, recall, and F1 proxy on the independent holdout](everyday_results/holdout_comparison.svg)

Six pretrained configurations were compared on development photographs only (YOLO11n, original broad YOLOE, expanded YOLOE-small and medium, Objects365-small and large). Direct and disjoint-label hybrid configurations were screened with confidence thresholds selected on development. The qualified direct winner was Objects365-small at 0.35. The frozen candidate and original baselines were then evaluated once on the separate holdout. The larger model's slower CPU timing did not pass our development latency constraint.

| Holdout configuration | Matched / 534 | Unmatched predictions | Recall | Precision proxy | F1 proxy | Categories with at least one match | Median cloud CPU seconds/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original broad YOLOE, 0.25 | 139 | 131 | 26.0% | 51.5% | 34.6% | 11 / 31 | 0.378 |
| YOLO11n COCO, 0.25 | 233 | 186 | 43.6% | 55.6% | 48.9% | 25 / 31 | 0.241 |
| **Selected Everyday, 0.35** | **315** | **97** | **59.0%** | **76.5%** | **66.6%** | **29 / 31** | **0.351** |

On the 25 shared COCO categories, the selected model's F1 proxy was 0.680 versus 0.544 for YOLO11n and 0.380 for broad YOLOE. On the six extra evaluated categories, the selected model matched 50 of 96 annotated objects. Only the 31 assessed labels count toward these results. The matched count and recall are based on the source-reference boxes, not exhaustive annotation.

A fixed, seeded random sample of 60 unmatched predictions per model was visually reviewed after selection. Candidate: 14 plausibly correct unmatched predictions, 26 incorrect or localization errors, and 20 ambiguous. COCO: 4, 32, and 24. Broad YOLOE: 10, 27, and 23. These sample counts illustrate incomplete or ambiguous reference labels; they are not an adjusted official precision estimate. No holdout labels were used to retune the model. Cloud CPU timings are for still images, not physical Mac webcam FPS.

Reproducibility files: the audited image IDs, source archive paths and SHA-256 hashes are in [development_manifest.csv](everyday_results/development_manifest.csv) and [holdout_manifest.csv](everyday_results/holdout_manifest.csv). [Audit exclusions](everyday_audit_exclusions.csv), [development selection](everyday_results/development_selection.csv), [frozen selection](everyday_results/frozen_selection.json), [holdout summary](everyday_results/holdout_provisional_summary.csv), and [unmatched sample review totals](everyday_results/unmatched_sample_summary.csv) are included. Public source raw photographs and model weights are not redistributed. See the [Objects365 dataset](https://www.objects365.org/) and [Ultralytics Objects365 documentation](https://docs.ultralytics.com/datasets/detect/objects365/) for original dataset and pretrained model details.

To reproduce using the official Objects365 v2 validation annotation file and locally available patches, place the annotation file at a chosen directory as val.json, archives in patches/patchNN.tar.gz, and run:

    python rebuild_everyday_data.py --metadata /path/to/objects365
    python compare_everyday.py --split development
    python select_everyday.py

Official YOLO26s Objects365 model: yolo26s-objv1-150.pt, available through the official Ultralytics asset download. Tested model SHA-256: 9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0. Software versions follow requirements.txt, except the cloud OpenCV CPU build and Linux PyTorch CPU wheel. Inference device was CPU.

## Video integration smoke test

A 20-frame silent, synthetically translated replay of one nonpersonal holdout desk image was processed through the new desktop entry point with the Everyday profile (optional smoothing enabled) and through COCO mode. We verified that both output videos contain all 20 frames, produce CSV detections, and report no detections in the final three entirely blank frames. On 111 eligible visible source-object/frame opportunities, Everyday matched 83 and COCO matched 72 at IoU ≥ 0.5. Everyday matched the table throughout the replay but missed the small phone in this particular clip (COCO matched it in six eligible frames); both missed the partial headphones. See [replay summary](everyday_results/replay_summary.csv). This synthetic smoke test verifies the video path and lack of lingering detections on blank frames; it is not an independent motion dataset, evidence of real-world temporal stability, or a Mac-camera frame-rate benchmark.
