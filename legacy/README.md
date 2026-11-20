# Legacy code (not part of the reproducible workflow)

- `count_dead_trees_per_hectare/` — the original per-hectare counting scripts. Replaced by
  `download_naip_from_pc/pipeline/07_aggregate_hectares.py` (which sums clipped points instead of
  "first tile to fill a cell wins"). Kept for reference; its old job logs are in `logs/`.

The Earth Engine NAIP download pipeline (`../download_naip_from_gee/`) is also superseded by the
Planetary Computer pipeline but stays in place: its `keys/` (Earth Engine service account) are
still read by `download_naip_from_pc/pipeline/00_export_nlcd_forest.py`. See its LEGACY.md.
