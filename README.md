# Field-Level Crop Classification for India

**Every field. Every crop. From space.**
An end-to-end, object-based crop-mapping pipeline. It extracts field boundaries from very-high-resolution imagery, summarises each field's Sentinel-1/2 time series, and classifies the crop in every field with XGBoost.

![Field-level crop map, Baran (Rajasthan), rabi 2021-22](outputs/figures/04_crop_map.png)

> 🎬 **Crop map showcase (76 s, 1080p):** [`outputs/video/crop_map_showcase.mp4`](outputs/video/crop_map_showcase.mp4). The interactive map, recorded frame by frame: Sentinel-2 and Google imagery, the traditional pixel-by-pixel result against the GeoAI field-level result, crop areas and crop highlighting.
>
> 🎬 **Explainer video (67 s, 1080p):** [`outputs/video/crop_classification_explainer.mp4`](outputs/video/crop_classification_explainer.mp4)

---

## Why object-based?

Pixel classifiers label 10 m pixels one by one, which produces "salt-and-pepper" maps that farmers, insurers and agencies cannot use. This pipeline works at the scale decisions are made: **the field**.

1. **Find every field.** A deep-learning model draws parcel boundaries on ~1 m imagery.
2. **Describe every field.** The **mean and median** of all pixels inside the field are computed for 10 spectral bands, 10 vegetation indices and Sentinel-1 radar, in each of 7 months.
3. **Classify every field.** An XGBoost model trained on surveyed Indian fields assigns a crop and a probability.

The result is one clean, attribute-rich polygon per field. It can be aggregated to village, block or district, and joined with cadastral, insurance or scheme data.

![Pipeline](outputs/figures/02_pipeline.png)

---

## Results at a glance

**Mapping area:** Baran district (Hadoti region), Rajasthan, a 4.5 km × 4.5 km square (**2,025 ha**). **Season:** rabi 2021-22.

| | |
|---|---|
| Fields delineated | **2,113** (1,678 ha, 83% of the area; median field 0.55 ha) |
| Crop area | Mustard **893 ha** (53%) · Wheat **432 ha** (26%) · Garlic **171 ha** (10%) · Gram **161 ha** (10%) · Fallow 18 ha |
| Accuracy, Rajasthan fields (spatial CV) | **80% overall** · Mustard F1 0.85 · Wheat F1 0.83 · Gram F1 0.62 · Garlic F1 0.47 |
| Accuracy, all 4 states, 9 crops (spatial CV) | **OA 73.7%** · κ 0.64 · weighted-F1 0.73 · macro-F1 0.53 |
| Median prediction confidence | **0.92** |

All accuracy figures come from **spatially grouped 5-fold cross-validation**: whole ~5 km blocks are held out, so the model is always tested on fields in places it has never seen. Random splits would inflate these numbers.

### Accuracy per crop (spatial CV, all states)

| Crop | Precision | Recall | F1 | Fields |
|---|---|---|---|---|
| Wheat | 0.80 | 0.85 | **0.82** | 2,024 |
| Fallow | 0.80 | 0.76 | **0.78** | 1,590 |
| Maize | 0.69 | 0.82 | **0.75** | 292 |
| Mustard | 0.64 | 0.65 | **0.65** | 987 |
| Gram (chickpea) | 0.64 | 0.59 | **0.61** | 58 |
| Sugarcane | 0.44 | 0.49 | 0.47 | 163 |
| Garlic | 0.59 | 0.34 | 0.43 | 47 |
| Rice (rabi) | 0.40 | 0.16 | 0.23 | 126 |
| Lentil | 0.00 | 0.00 | 0.00 | 102 |

<p float="left">
  <img src="outputs/figures/06_confusion_matrix.png" width="49%"/>
  <img src="outputs/figures/07_class_and_state_accuracy.png" width="49%"/>
</p>

### The time series is what makes it work

The **ablation study** reruns the same spatial CV with growing feature sets. Moving from a single Sentinel-2 image to the full object-based time series raises macro-F1 from **0.43 to 0.53 (+23%)** and overall accuracy from **66% to 73%**.

![Ablation](outputs/figures/09_ablation.png)

Each crop has its own calendar. Mustard is sown early, green by December and harvested by March. Wheat peaks in February and stays green into March. The model reads these signatures, and January's fog gaps are covered by Sentinel-1 radar.

![Crop phenology](outputs/figures/05_crop_phenology.png)

<details>
<summary><b>More figures</b>: study area, field delineation, NDVI season, feature importance, confidence</summary>

![Study area](outputs/figures/01_study_area.png)
![Field delineation](outputs/figures/03_field_delineation.png)
![NDVI season](outputs/figures/10_ndvi_season.png)
![Feature importance](outputs/figures/08_feature_importance.png)
![Prediction confidence](outputs/figures/11_prediction_confidence.png)

</details>

---

## Method

| Stage | What happens | Key choices |
|---|---|---|
| **1. Ground truth** | [AgriFieldNet India](https://doi.org/10.34911/rdnt.wu92p1): 5,551 field-surveyed parcels (IDinsight) in UP, Rajasthan, Bihar and Odisha. Field-ID rasters are vectorised, and fields split across chips are dissolved. | Fields < 4 pixels dropped. Classes with < 45 fields (Potato, Green pea, Berseem, Coriander) excluded. **5,389 fields, 9 classes.** |
| **Season check** | The dataset ships without dates. Features for three candidate rabi seasons were extracted and compared by cross-validated accuracy. | 2021-22 wins clearly (0.62 vs 0.51 and 0.55) and is used for training and mapping. |
| **2. VHR basemap** | XYZ tiles mosaicked into a georeferenced GeoTIFF (zoom 17, ~1.1 m). | Provider is pluggable: `esri` (default), `google`, `bing`. See *Licensing*. |
| **3. Field delineation** | [Delineate Anything v2](https://github.com/Lavreniuk/Delineate-Anything), a YOLO11 instance-segmentation model trained on a global, multi-resolution field-boundary dataset. Runs as tiled inference with 50% overlap and a core-centroid rule (no duplicates or edge fragments), then a label raster is polygonised. | Input resampled to **3.6 m with CLAHE**. Native 1 m over-segments into crop rows, and a global stretch breaks tiles near villages (see `docs/METHODOLOGY.md`). Clean-up drops pieces < 0.1 ha, > 30 ha, or with compactness < 0.2 (roads, canals). |
| **4. Object features** | Google Earth Engine: Sentinel-2 L2A with **Cloud Score+** masking, monthly median composites (Oct–Apr). Bands B2–B12 plus NDVI, EVI, SAVI, GNDVI, NDRE, CIre, NDMI, NDWI, NDYI and PSRI. Sentinel-1 VV, VH and VH/VV. **Mean and median per field** via `reduceRegions`, plus phenology metrics (peak, peak month, amplitude, AUC, green-up and senescence slopes). | **349 features per field.** Period names are season-relative (`p01`…`p07`), so a trained model can be applied to another year. |
| **5. XGBoost** | Multi-class `hist` trees (GPU when available), square-root class weighting, strong regularisation (labels are noisy, fields small). | Spatial `StratifiedGroupKFold` with ~5 km blocks. Early stopping on an inner, also spatially grouped, split. The final model is refit on all data. Explanations via TreeSHAP. |
| **6. Outputs** | Crop, confidence, top-1 vs top-2 margin and all class probabilities per field. | GeoPackage + GeoJSON + area table. |

The full set of design decisions and experiments is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## Quick start

```bash
# 1. Install (Python >= 3.10)
pip install -e .            # or: pip install -r requirements.txt

# 2. Authenticate Google Earth Engine once, and set your Cloud project in configs/default.yaml
earthengine authenticate    #   earth_engine.project: <your-project-id>

# 3. Run everything (about 15 min on a laptop; Earth Engine does the heavy lifting)
cropclass run all

# ...or step by step (every step caches its outputs)
cropclass steps
cropclass run labels training-features train
cropclass run basemap delineate aoi-features predict
cropclass run s2-previews pixel-baseline figures
```

### Map another district or season

```bash
# New area: set aoi.center / aoi.size_km in a copy of the config
cropclass run basemap delineate aoi-features predict figures -c configs/my_district.yaml

# Same area, a later season (the model uses season-relative months)
cropclass run aoi-features predict -s season.name="Rabi 2024-25" -s season.start=2024-10-01 -s season.end=2025-04-30
```

> ⚠️ Applying the 2021-22 model to another year or region works because features are season-relative. Accuracy should still be confirmed with a few field checks: sowing dates shift between years. For production, retrain with local labels for the target season.

---

## Repository layout

```
├── configs/default.yaml          # every parameter: AOI, season, basemap, model, features, XGBoost
├── src/cropclass/
│   ├── cli.py                    # `cropclass run ...`
│   ├── pipeline.py               # cached, idempotent pipeline steps
│   ├── config.py                 # typed (pydantic) configuration
│   ├── data/                     # AgriFieldNet download + vectorisation, AOI helpers
│   ├── imagery/                  # XYZ basemap mosaicking, Earth Engine S1/S2 stacks
│   ├── segmentation/             # Delineate Anything v2 tiled inference + polygon cleaning
│   ├── features/                 # zonal statistics (mean/median), phenology metrics
│   ├── modeling/                 # dataset prep, spatial CV, XGBoost, SHAP, ablation, prediction
│   ├── viz/                      # validated colour system, figures
│   └── utils/                    # logging, robust HTTP, SSL trust store
├── tests/                        # offline unit tests (pytest)
├── docs/METHODOLOGY.md           # design decisions, experiments, limitations
├── outputs/
│   ├── figures/                  # 11 publication-ready PNGs
│   ├── video/                    # showcase + explainer MP4s and stills
│   ├── predictions/              # crop map (GeoPackage, GeoJSON)
│   ├── metrics/                  # CV metrics, OOF predictions, SHAP importance, ablation, area table
│   └── models/xgboost/           # trained model + metadata
└── data/                         # downloaded & intermediate data (git-ignored, reproducible)
```

### Output schema: `outputs/predictions/aoi_crop_map_<season>.gpkg`

| Column | Meaning |
|---|---|
| `field_id` | Unique field id |
| `area_ha`, `perimeter_m`, `compactness` | Field geometry metrics |
| `seg_confidence` | Delineation model confidence |
| `crop` | Predicted crop |
| `confidence` | Probability of the predicted crop |
| `margin` | Top-1 minus top-2 probability (low = ambiguous, worth a field check) |
| `p_<Crop>` | Probability of every class |

---

## Limitations, stated plainly

- **Rare crops are hard.** Lentil (UP) is not separable at 10 m in mixed smallholdings. Garlic (47 labels) and rabi rice are weak. More labels are the fix, not more model.
- **Garlic area in the map is the least certain** (recall 0.39 in Rajasthan, mean confidence 0.69). Mustard and wheat, 79% of the area, are the most reliable.
- **One labelled season** (2021-22). Multi-year labels would make the model robust to sowing-date shifts.
- **Basemap date ≠ season date.** Boundaries come from the current basemap mosaic. Field layouts are usually stable, but re-parcelling since 2022 can occur.
- Delineation leaves ~17% of the area unmapped: villages, roads, drainage, orchards, and some under-segmented hazy patches.

---

## Data, models & licensing

| Component | Source | Licence / terms |
|---|---|---|
| Ground truth | AgriFieldNet Competition Dataset v1.0, Radiant Earth Foundation & IDinsight (2022), [doi:10.34911/rdnt.wu92p1](https://doi.org/10.34911/rdnt.wu92p1) | CC-BY-4.0 |
| Sentinel-1/2 | Copernicus (ESA) via Google Earth Engine; Cloud Score+ (Google) | Copernicus open licence; Earth Engine terms |
| Basemap | Esri World Imagery (default) | Esri terms of use. **Google imagery may not be used to derive vector data (e.g. tracing boundaries) under the Google Maps Platform terms.** For commercial delivery, use licensed VHR imagery (e.g. Airbus, Maxar, Planet SkySat); the pipeline accepts any RGB GeoTIFF. |
| Field delineation | Delineate Anything v2, Lavreniuk et al. ([GitHub](https://github.com/Lavreniuk/Delineate-Anything)) | **AGPL-3.0 weights.** Commercial SaaS use triggers AGPL obligations; consider a commercial licence or retraining. |
| India boundary in figures | Natural Earth, India point-of-view edition | Public domain |

## Citation

```bibtex
@software{cropclass_india,
  title  = {Field-Level Crop Classification for India: object-based Sentinel-1/2 + XGBoost},
  year   = {2026},
  note   = {Delineate Anything v2 field boundaries, AgriFieldNet ground truth}
}
```
