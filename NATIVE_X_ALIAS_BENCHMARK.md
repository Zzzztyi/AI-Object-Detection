# Exact taxonomy names for the independent native X review

A user may search for a valid object by a different spelling than the detector's native category. This release maps nine exact target queries to equivalent native label names **only in the independent larger-model review**. Examples are `cutting board` → `cutting/chopping board`, `trash can` → `trash bin/can`, `gloves` → `glove`, and `hair dryer` → `hair drier`. The intentionally broad query `headphones or earphones` includes both named categories. Narrower `earphones` and `headphones` remain distinct. Descriptive/color phrases never gain broad native aliases.

The normal live detector, scene counts, CSV export, ordinary target filtering, and text prompts are unchanged. This is a target-label alignment improvement, **not a new model or an increase in whole-scene detector accuracy**. Results are still unconfirmed predictions. In Everyday mode request the exact-label larger-model check in the dashboard, or use `--find` and P then D in the live app.

## Predeclared selection and independent results

A broader development variant changed ordinary target matching as well as X review. On 140 previously audited photos (105 references, 65 verified negatives) it increased ordinary reference matches 9→29 but introduced a new target-absent hit, so it was rejected. The X review on that development set matched 56 references with no target-absent hits. We froze the narrower X-only method before selecting another photo-disjoint source set. No threshold or category selection was adjusted after this new evaluation.

The separate source-only sample was taken from local official Objects365 v1/v2 validation archives, excluding known earlier IDs, hashes and near-duplicate perceptual hashes. The archives are not new and original model pretraining overlap cannot be ruled out. Before inference, 181 source reference boxes and 98 proposed negative scenes were reviewed; 113 localized source references and 60 visibly target-absent queries remained on 131 distinct photos. Eight target types had valid positive references. The ninth supported exact query, earphones, had four target-absent controls but no available new positive reference; its independent positive recognition performance is not established.

The X model ran at its existing fixed 0.45 threshold. The comparison uses the same X predictions through the previous and new exact-label filters, with one-to-one source box matching (IoU ≥ 0.50). The previous filter had zero matches for this deliberately selected vocabulary-gap cohort, not zero general detection capability.

| Metric | Previous X exact-label filter | Proposed X-only taxonomy filter |
|---|---:|---:|
| Source-reference matches | 0/113 | **57/113** |
| Reference recall | 0% | **50.4%** |
| Unmatched predictions | 0 | 12 |
| Precision proxy | Undefined (no predictions) | 82.6% |
| Verified target-absent queries with a candidate | 0/60 | **0/60** |

| Query | References | New X matches |
|---|---:|---:|
| Cutting board | 16 | 8 |
| Gloves | 15 | 13 |
| Grape | 26 | 5 |
| Hair dryer | 8 | 4 |
| Headphones or earphones | 16 | 8 |
| Pineapple | 12 | 2 |
| Soccer ball | 10 | 9 |
| Trash can | 10 | 8 |
| Earphones | 0 | 0 |

All eight frozen numerical criteria passed. In a separate inspection of every one of the 69 newly included boxes, 63 pointed to visibly correct objects with usable boxes, three had poor localization, two were ambiguous, and one red audio object was conservatively classified as wrong. The separate frozen visual gate passed (63/69 = 91.3% clearly correct; at most 3 clearly wrong). Some unmatched boxes looked like real targets omitted or differently localized by the source annotation. The 63 visual confirmations do not replace the 57/113 source-reference result. No analysis of source-negative hits establishes universal absence detection.

## Reproduction

Place original source validation archives in `<metadata>/patches/patchNN.tar.gz` and install project dependencies. The frozen manifest names each source archive and the exact image SHA-256. The official Objects365 X checkpoint is the same one used by the earlier [native X benchmark](NATIVE_X_BENCHMARK.md).

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python benchmark_larger_alias.py --metadata /path/to/metadata
```

The script verifies image hashes and the frozen policy, executes the actual release's independent X filter, and asserts exact counts and per-query results. A separate clean reproduction from the original archived pixels exactly reproduced every frozen count, per-query count and precision/recall/F1 proxy. Source-only screening, policy, summary, candidate coordinates and the visual audit are provided in `larger_alias_results/`. No raw images or pretrained weights are redistributed.

This release changes native label alignment only for a deliberately conservative list of exact queries; many other objects and color attributes still cannot be verified. Physical camera speed and performance on the user's Mac remain unmeasured.

## Software integration

All 58 automated tests passed. An actual Streamlit check of a source photo with the Chinese query `砧板` (cutting board) returned no ordinary exact scene target, then one independent unconfirmed X board result when requested; the original scene tables and metrics remained identical, and no text-model pass ran. An actual six-frame recorded-video replay used P → D → P on the same target: six normal S passes, one paused X review, final two blank frames empty, and byte-identical standard CSV output. The review window closed on resume; only the GUI was mocked. Neither check measures physical Mac-camera performance.
