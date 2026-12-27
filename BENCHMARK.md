# Object detection pilot benchmark

## Data and methodology

The initial Mac pilot contained 33 downloaded JPEGs. Only 17 decoded fully; the same uploaded files were retested on a Linux CPU with Ultralytics 8.4.259 and PyTorch 2.16.0. YOLO11n reproduced its 15 true positives, 20 false positives, and 21 missed boxes. YOLOE returned 19 true positives, 36 false positives, and 17 missed boxes (one fewer false positive than on the Mac). Visual inspection showed that some reference boxes were unsuitable for individual-item scoring: they covered entire shelves or unrelated objects. For example, the source JPEG for image 0a3873442ad329c2 was re-downloaded, its SHA-256 matched the uploaded JPEG, and its EXIF orientation was 1; the official Book box still covered the piano. This is an annotation ambiguity, not a global rotation bug.

All 33 images were recovered from the official image host and independently decoded. A disjoint 61-image candidate set was then drawn from Open Images validation, excluding images containing group, depiction or truncated flags for selected classes and scenes with more than five labeled instances. The reference boxes were manually reviewed **before the new benchmark predictions**. See `audit_exclusions.csv` for the removed image IDs and reasons. The curated calibration set contains 26 photos, and the independent holdout contains 46 photos (47 annotated objects in the three shared classes plus 11 ordinary eyeglasses). These are small, curated pilot samples, not the entire Open Images benchmark.

Both models use pretrained weights, 640-pixel inference size, and box IoU >= 0.50. Same-class detections are matched once against individual reference boxes. Explicitly verified negative classes count as false positives; predictions for unreviewed classes are ignored, and positive image labels without usable boxes are not scored. YOLO11n's broader COCO `cup` class is mapped to Open Images `Coffee cup`; this is an imperfect taxonomy match. Eye glasses are reported separately because YOLO11n does not support that class. Thresholds 0.25–0.75 were evaluated on calibration only. The strongest shared-class F1 occurred at 0.25. A precision-first operating point was selected separately for shared-class calibration precision >= 0.90 with maximum recall (0.45). The holdout did not determine the operating points.

The raw pixel orientation is preserved, in accordance with the [Open Images rotation note](https://storage.googleapis.com/openimages/web/2018-05-17-rotation-information.html). The official [Open Images dataset](https://storage.googleapis.com/openimages/web/download_v7.html) supplies image IDs and labels; images are downloaded from its [CVDF image host](https://github.com/cvdfoundation/open-images-dataset). See the original [evaluation protocol](https://storage.googleapis.com/openimages/web/evaluation.html) for the official benchmark; our simplified pilot does not implement its hierarchy/group rules or official mAP. No image is republished in this repository. See original image metadata for attribution/license details before publishing samples.

## Reproduce

```bash
python rebuild_benchmark_dataset.py
python benchmark.py
python compare_profiles.py
```

The first command restores the exact published image-ID manifest. The second evaluates the two models and emits the calibration sweep, holdout counts, metrics and focused profile. The third compares the original broad webcam vocabulary against the precision-first focused profile. Inference was run on CPU; physical-camera FPS and macOS permissions were not tested in the cloud.

## Independent holdout results: shared classes

![Precision and recall comparison](benchmark_results/precision_recall.svg)

| Model / assessed prompt vocabulary | Confidence | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| YOLO11n fixed vocabulary | 0.25 | 94.74% | 76.60% | 84.71% |
| YOLOE original broad webcam mode | 0.25 | 81.82% | 76.60% | 79.12% |
| YOLOE four-class focus | 0.25 | 90.00% | 76.60% | 82.76% |
| YOLOE four-class precision-first | 0.45 | 96.97% | 68.09% | 80.00% |

The focused desk mode reduced counted shared-class false positives from 8 to 4 relative to the original broad webcam mode, without reducing aggregate recall. Its narrower vocabulary cannot detect arbitrary classes outside the four selected prompts. The precision-first mode reduced those false positives to 1, but missed 15 instead of 11 common-class boxes. The broad and balanced desk modes each matched 5 of 11 annotated eyeglasses with no counted false positives; the precision-first mode missed every eyeglasses annotation. The balanced desk mode is recommended for those four objects. YOLO11n remains strong for the three common classes. This is expanded category coverage and a measured precision/recall tradeoff, not proof of better overall accuracy. No retraining or general performance claim is made.

The separate eraser probe is exploratory and does not contribute to the benchmark. The original broad prompt list missed both annotated erasers available in the Open Images test boxes; there were no erasers in the selected Open Images validation boxes and no distinct hair-comb class in the boxable vocabulary. Lowering confidence to 0.08, testing four text-vocabulary variants, and cross-referencing one eraser photo against the other with YOLOE visual prompts did not produce an eraser match for either example. These exploratory examples are too few to draw general conclusions, but they show the remaining limitation. More diverse individually annotated erasers and combs are needed before a credible custom-training experiment.

Reproduce the two-example probe:

```bash
python download_eraser_examples.py
python eraser_probe.py
python eraser_visual_probe.py
```
