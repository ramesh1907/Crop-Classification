"""cropclass: field-level (object-based) crop type mapping for India.

Pipeline
--------
1. ``data``          - ground-truth crop labels (AgriFieldNet India, IDinsight / Radiant Earth)
2. ``imagery``       - very-high-resolution basemap tiles + Sentinel-2 L2A time series (Earth Engine)
3. ``segmentation``  - field boundary delineation (Delineate Anything v2, YOLO11-seg)
4. ``features``      - per-field zonal statistics (mean / median) of bands and spectral indices
5. ``modeling``      - XGBoost classifier with spatially grouped cross-validation
6. ``viz``           - publication-quality figures
"""

__version__ = "1.0.0"
