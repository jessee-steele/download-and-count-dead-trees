# Superseded: Earth Engine NAIP download pipeline

NAIP tiles are now downloaded from Microsoft Planetary Computer by
`../download_naip_from_pc/pipeline/` (see its README.md). This folder is kept because:
- `keys/` holds the Earth Engine service-account key used by the PC pipeline's NLCD forest-mask
  export (`00_export_nlcd_forest.py`, run once per state; `envs/naip` environment);
- the EE tiles downloaded earlier were used to check the PC resampling (pixel-identical with
  point-sampled bilinear).
Nothing here is run by the current workflow. The numbered top-level scripts and
`ignore_for_now/` are older still than `pipeline/`.
