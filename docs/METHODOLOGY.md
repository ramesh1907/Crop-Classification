# Methodology & design decisions

This document records *why* the pipeline is built the way it is, including the experiments behind each choice. Every number comes from the run in `outputs/` unless noted.

## 1. Ground truth: AgriFieldNet India

- **Source:** Radiant Earth / IDinsight AgriFieldNet Competition Dataset v1.0 (CC-BY-4.0), downloaded from the public Azure mirror. It contains 1,165 chips (256 × 256 px at 10 m) and **5,551 surveyed fields** in Uttar Pradesh, Rajasthan, Odisha and Bihar.
- **Vectorisation:** each chip's `field_ids` raster is polygonised per UTM zone and reprojected to WGS84. Fields cut by chip edges are dissolved by `field_id`.
- **Filtering:**
  - Fields under 4 S2 pixels are dropped: their means are dominated by mixed edge pixels.
  - Classes with fewer than 45 fields are dropped: Potato, Green pea, Berseem, Coriander and the heterogeneous "Other crops".
  - Rows with more than 50% missing features are dropped.
  - Final set: **5,389 fields, 9 classes.**
- **Which season?** The labels carry no acquisition date. Features were extracted for the rabi seasons 2020-21, 2021-22 and 2022-23 and compared by spatial-CV accuracy: 0.514, **0.619** and 0.551. The clear peak at 2021-22 is used for all training and mapping.

## 2. Area of interest

Baran district (Hadoti), Rajasthan, centred at 76.60 °E, 25.00 °N, 4.5 × 4.5 km = **2,025 ha**. It was chosen because it has:

1. Large, clearly bounded rabi fields, visible on VHR imagery.
2. A mustard / wheat / gram / garlic crop mix that the Rajasthan labels cover well (Rajasthan spatial-CV OA 0.80).
3. Little tree cover or settlement.

## 3. Field delineation

**Model:** Delineate Anything v2 (YOLO11-seg; AGPL-3.0 weights). Inference is tiled: 512 px tiles with 50% overlap. A detection is kept only if its centroid falls in the tile's central core and at least 50% of its pixels are not already claimed. Detections are painted into a label raster in confidence order, then polygonised. This avoids the duplicates and edge fragments that naive tile-merging produces.

**Experiments (AOI subset):**

| Input | Result |
|---|---|
| Native 1.1 m | Over-segmented: 6,539 fragments on the test subset. A global 2–98% stretch made it worse, with ~1,000 tiny detections per tile around villages |
| **3.6 m + CLAHE (chosen)** | **2,113 fields, 1,678 ha, median 0.55 ha**; boundaries follow bunds |

Down-sampling puts Indian smallholder fields at the scale the model was trained on. CLAHE restores the local bund contrast that haze removes.

**Clean-up:**

- Clip to the AOI.
- Morphological close (±1.5 m buffer).
- Simplify at a 1.5 m tolerance.
- Explode multipolygons.
- Drop parts under 0.1 ha or over 30 ha.
- Drop parts with Polsby-Popper compactness under 0.20, which removes roads, canals and drainage lines.

## 4. Object-based features

All extraction runs server-side in Google Earth Engine (high-volume endpoint), with `reduceRegions` on Morton-ordered spatial chunks of 150 fields, 10 in parallel.

| Group | Detail | Count |
|---|---|---|
| Sentinel-2 bands | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12; monthly median composites, Cloud Score+ `cs_cdf ≥ 0.6` | 10 × 7 months × 2 stats |
| Spectral indices | NDVI, EVI, SAVI, GNDVI, NDRE, CIre, NDMI, NDWI, NDYI, PSRI | 10 × 7 × 2 |
| Sentinel-1 | VV, VH (dB), VH/VV; monthly mean, IW GRD | 3 × 7 × 2 |
| Phenology | For NDVI, NDYI, NDMI and NDRE: max, min, amplitude, AUC, std, peak month. For NDVI also: green-up and senescence slope, valid months | 27 |
| **Total** | | **349** |

- **Statistics:** each field gets both the **mean** (uses every pixel) and the **median** (robust to boundary pixels and residual cloud).
- **Season-relative naming:** months are named `p01` (October) … `p07` (April), not by calendar date, so a model can be applied to another year.
- **Gaps:** January 2022 is 33% missing in S2 because of winter fog over the Indo-Gangetic plain. XGBoost handles NaN natively, and S1 radar has no gaps, which is why adding S1 helps.

## 5. Model

- **XGBoost** `hist`, GPU when available.
  - `max_depth 4`, `min_child_weight 5`, `subsample 0.8`, `colsample_bytree 0.3`, `lambda 5`, `alpha 0.1`, learning rate 0.03.
  - The regularisation is strong on purpose: the labels are noisy and the fields are small.
- **Class weights:** inverse square root of class frequency. This lifts the minority crops without wrecking the precision of the majority crops.
- **Validation:** `StratifiedGroupKFold` (5 folds), with groups as **0.05° blocks (~5.5 km, 604 blocks)**. Neighbouring fields share soil, sowing date and surveyor, so random splits would leak.
  - Early stopping uses an inner split that is also grouped.
  - The final model is refit on all data with 1.1 × the median best iteration (420 trees).
- **Explanations:** TreeSHAP (`pred_contribs`), with mean |SHAP| aggregated per feature and per family.

### Results (spatial CV)

OA **0.737**, κ **0.638**, weighted-F1 **0.729**, macro-F1 **0.526**.

Per state:

| State | OA | Fields |
|---|---|---|
| Odisha | 0.91 | 1,141 |
| Rajasthan | 0.80 | 834 |
| Uttar Pradesh | 0.67 | 2,761 |
| Bihar | 0.65 | 653 |

### Ablation (same folds)

| Feature set | Features | Macro-F1 | OA |
|---|---|---|---|
| Single date (Feb) S2 bands | 10 | 0.429 | 0.663 |
| S2 bands, monthly time series | 70 | 0.516 | 0.717 |
| + indices (mean) | 140 | 0.511 | 0.718 |
| + median statistic | 280 | 0.517 | 0.721 |
| + Sentinel-1 | 322 | 0.523 | 0.734 |
| + phenology | 349 | **0.527** | 0.732 |

Findings:

- **Temporal information is the dominant gain** (+0.09 macro-F1).
- Indices add little for trees once all bands are present, but they make SHAP explanations readable.
- S1 adds about 1.3 points of OA, mostly by filling the fog gap.

Tried and **not** adopted:

- A one-hot region feature (no gain, and it hurts transfer).
- Keeping the rare classes (they stay at ~0 F1 and add noise to the others).

### Pixel-based baseline (the traditional approach)

`cropclass run pixel-baseline` classifies every 10 m pixel on its own. It uses the same Sentinel-1/2 stack, the same surveyed fields (up to 40 pixels per field) and the same XGBoost settings, with no field boundaries. It exists to show clients the difference, and it is the "Traditional" layer in the map video.

On one spatially grouped hold-out fold:
- **68.6%** of pixels are correct.
- Taking each field's majority pixel gives **73.4%** of fields correct.
- On average only **85%** of a field's pixels agree on one crop, so most farms contain pixels of two or more crops.

These are single-fold figures, so they are indicative rather than strictly comparable with the 5-fold object-based results.

Area estimates over the AOI (ha):

| Crop | Pixel-based | Field-level (GeoAI) |
|---|---|---|
| Mustard | 988.3 | 893.3 |
| Wheat | 473.3 | 431.6 |
| Garlic | 224.7 | 170.5 |
| Gram | 240.0 | 160.8 |
| Fallow | 75.6 | 18.5 |
| Other crops | 23.2 | 3.5 |

The pixel map has no notion of "not a field", so roads, villages and drains are counted as crops. Its total cropped area is inflated, and mixed pixels shift area between crops.

## 6. Known limitations

1. Lentil (F1 0) and rabi rice (0.23) are not separable with these labels at 10 m. Garlic is moderate.
2. The labels are one season and four states. Sowing-date shifts in other years reduce accuracy unless the model is retrained.
3. The basemap is a recent mosaic, not dated to 2021-22.
4. About 17% of the AOI holds no field polygon: settlements, roads, orchards, some hazy blocks.
5. Licensing:
   - The Delineate Anything weights are AGPL-3.0.
   - Google basemap tiles must not be used to derive boundaries under the Google Maps Platform terms. Esri is the default; for commercial work, supply licensed VHR imagery as any RGB GeoTIFF.
