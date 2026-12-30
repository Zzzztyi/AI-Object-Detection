# Extra-category supplement: independent evidence

The optional paused-frame review adds a fixed vocabulary of ten specific everyday categories. The fast Objects365 detector remains the default; neither its boxes nor its exports are replaced. This is a two-model, on-demand CPU check, not a continuous high-FPS detector.

## Method

- Official [MM Grounding DINO base-all](https://huggingface.co/openmmlab-community/mm_grounding_dino_base_all) proposes current-image boxes using explicit target and confuser phrases. Each phrase is scored from the mean of its exact token probabilities.
- Official [SigLIP2 base patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) verifies ambiguous proposals with a tight crop and a 15% padded crop. Both must pass a fixed relative similarity margin unless the detector passes a development-selected direct acceptance threshold. Same-label duplicate and nearly identical cross-label boxes are suppressed.
- Model revisions, file sizes and SHA256 checksums are pinned in `expanded_profile.json`. The two official safetensor checkpoints are downloaded only on explicit preparation, about 2.44 GB total plus processor files. No custom repository code is executed.
- Scores shown are detector scores, not probabilities that a prediction is correct. The semantic margin is a relative comparison, not an independently calibrated accuracy probability.

## Two separate independent evaluations

The candidate and thresholds were frozen before either evaluation. The earlier scoped source-held evaluation had partial labels in some multi-object photographs, so its unmatched score was a conservative proxy. It **did not pass** the original 0.80 proxy threshold. Rather than change the thresholds or retrospectively alter those references, a new source-reserved cohort was fully audited across all ten categories before running the unchanged candidate.

| Result | First scoped cohort | New exhaustive-in-scope cohort |
|---|---:|---:|
| Images | 131 | 148 |
| Reference boxes | 108 | 102 |
| Exact baseline matches | 4 | 0 |
| Exact supplement matches | 68 | 61 |
| Scoped/new unmatched predictions | 19 | 5 |
| Precision proxy | 78.2% | 92.4% |
| Reference recall | 63.0% | 59.8% |
| Assessed negative scenes with a hit | 0/48 | 0/65 |
| Clear correct boxes (manual review, all outputs) | 82/89 | 61/66 |

The second cohort passed the predeclared gates: at least 100 references and 40 verified full-scope negative scenes, recall at least 55%, precision proxy at least 80%, at least six classes with three matches over at least two scenes, at most one negative scene with a detection, at least 85% manually clear candidates, and at most two clear cross-class mistakes. All 66 emitted predictions were inspected: 61 clear correct, two clear class mistakes (ordinary squeeze soap bottle and a knit beanie), one duplicate/poorly localized box, one other poorly localized box and one ambiguous possible dispenser. These limitations remain. The first cohort's separate failed gate remains visible; no threshold was adjusted using either cohort.

**Exact label versus broad label:** The native detector emitted 493 broad-scene detections in the new cohort, including generic bottles, cups, hats, cookware and liquid soap. The exact-label comparison counts only predefined exact native aliases for the tested categories (tape, pencil case, measuring cup). It does **not** mean the native detector failed to see all objects. A descriptive, post-hoc coarse-family match check gives 27 of 102 references when generic bottle→perfume, cup→measuring cup, pot/pan→frying pan, hat→swim cap and liquid soap→soap dispenser are allowed. This is not the predefined promotion metric and those broad labels should not be presented as exact recognition.

## Tested specificity by class (new cohort)

| Category | Matched / reference boxes | Distinct scenes matched |
|---|---:|---:|
| Coin | 12/13 | 10 |
| Perfume | 9/11 | 7 |
| Sewing machine | 12/12 | 10 |
| Frying pan | 2/14 | 2 |
| Swim cap | 10/11 | 8 |
| Door handle | 1/14 | 1 |
| Soap dispenser | 5/5 | 5 |
| Adhesive tape | 4/9 | 4 |
| Pencil case | 1/1 | 1 |
| Measuring cup | 5/12 | 5 |

Seven categories (coin, perfume, sewing machine, swim cap, soap dispenser, adhesive tape, measuring cup) met the per-category three-match/two-scene coverage criterion. Frying pan, door handle and pencil case are included in the frozen profile but have limited evidence, including only one pencil case reference. The model does not reliably recognize every household object; comb and badminton shuttlecock are not part of this approved supplemental profile.

## Reproduce

The manifests in `expanded_results/` contain the exact source IDs, authorized original/source URLs, attribution, image hashes, pixel-space boxes, scopes and negative status. No source photos or weights are redistributed. The 148-image cohort was selected from Open Images source TRAIN as an explicitly reserved project holdout, with project prior candidate IDs, exact hashes and near duplicates excluded. 271 source leads were drawn before model inference (211 available photos, 63 excluded after source-only review for ambiguity, composite images, duplicate scenes or source class errors). Each retained scene was visually audited for the ten listed categories before inference; labels outside those categories are not assessed. Foundation-model pretraining overlap is unknown. The separate 131-image cohort combined official source TEST with reserved source TRAIN. This is not a representative physical Mac webcam benchmark.

After explicit preparation, place the exact corresponding source image bytes as `<source_id>.jpg` in a local directory. Run:

```bash
python benchmark_expanded.py --images-dir /path/to/source-photos --output runs/expanded-exhaustive.json --cohort exhaustive
python benchmark_expanded.py --images-dir /path/to/scoped-photos --output runs/expanded-scoped.json --cohort scoped
```

The cloud CPU median for the new two-model evaluation was 10.35s per image (95th percentile 14.12s), excluding initialization. This is expensive relative to ordinary live inference and is deliberately only invoked by the user on demand. Actual physical Mac latency is unmeasured. Output is local; source photos are not uploaded. Model files are supplied by the original publishers under their stated licenses.

## Integration regression checks

- 68 code tests passed. Three held-out photos (including a verified negative) produced the same labels and boxes as the frozen evaluation; all retained coordinates matched within IoU > 0.995 and model scores within 0.005.
- Actual two-frame recorded-video replay: the ordinary detection CSV was byte-identical with and without a requested extra-category scan. Eight coins appeared in the separate review; requesting the unchanged paused frame twice used one real model inference (first 50.16 s including initialization, cached repeat 0.01 s on the cloud computer).
- Actual Streamlit AppTest with both local models: ordinary tables, metrics and the existing empty-scene warning were preserved; two requests for the same uploaded image displayed the three additional coin boxes and reused one actual supplemental inference. No physical Mac webcam performance was measured.
