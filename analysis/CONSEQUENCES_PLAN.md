# Ecosystem-function consequences of tree mortality — pilot (OR, CO)

Started 2026-11-29. Pilot states: **OR** (merged-map year 2022, plus the 2012–2022 time series) and **CO** (2021).
Topics, in order: 1 productivity & resilience, 2 carbon, 3 water & energy, 4 fuels & future fire, 5 habitat.

## Common rules
- Mortality map: merged 1-ha map, water- and 1985-forest-masked (`_merged/hectares_merged_md1_clipped_watermasked_forest1985.tif`);
  Oregon years 2012–2022 from `_analysis/or_timeseries/or_stack_*.tif` (looked up by coordinate).
- Quality: fully imaged hectares (covered_frac ≥ 0.99), NAIP flown May 1–Aug 31 (larch/aspen leaf-off problem).
- **Fire exclusion** (mortality detection not robust to fire): drop hectares within 200 m of an MTBS perimeter
  (1984 .. NAIP year) or with LCMS fire (wildfire/prescribed, any year to Y) on ≥ 5 % of the hectare.
  Topic 4 uses fire *after* the NAIP date as the outcome (allowed).
- Strata (dead trees/ha in the NAIP year): control 0–1 (OR: ≤ 2 in every year 2012–2022), 5–24, 25–49, 50–99, ≥ 100.

## Data
| Topic | Data | Where | Coverage |
|---|---|---|---|
| 1 | Annual summer (Jun 15–Sep 15) median Landsat C2 L2 NIRv, SAVI (TM/ETM+ harmonised to OLI as step 12), 1990–2024 | Earth Engine | stratified sample of hectares |
| 2 | ESA CCI AGB v5 (100 m; 2007, 2010, 2015–2022) + SD | Earth Engine | same sample |
| 3 | Landsat LST (same composites), OpenET ensemble ET (annual + May–Sep), 2000–2024 | Earth Engine | same sample |
| 4 | MTBS burned-area boundaries (≤ 2024) | Earth Engine → GeoJSON → rasterised locally | full coverage |
| 5 | Dead-tree maps only | local | full coverage |
| all | 3DEP elevation/slope/aspect, Hansen treecover2000, LCMS land cover | Earth Engine / existing | sample |

## Designs
1. **Productivity**: event study of annual NIRv/SAVI — mortality hectares vs matched controls (matched on pre-period
   NIRv 1995–2005, elevation, treecover2000, distance ≤ ~10 km). Metrics: maximum drop, current deficit, recovery slope;
   dose–response by dead trees/ha; by NIRv tercile (green understory). Oregon: onset bracketed by NAIP years.
2. **Carbon**: ΔAGB (2010 → 2021/22) of mortality vs control hectares; slope = Mg AGB per dead tree; scale to
   pilot-state totals (C = 0.47 × AGB); compare with what Landsat loss maps would imply.
3. **Water & energy**: summer LST and ET differences vs controls over time; dose–response.
4. **Fire**: does mortality in Oregon 2012/2014/2016 (CO 2021) raise the probability of burning afterwards
   (MTBS to 2024)? Logistic / survival models with location, elevation, greenness; spatial blocking.
5. **Habitat**: snag-density distribution and area above thresholds (5, 10, 25, 50 / ha), snag-patch sizes,
   Oregon change 2012–2022.

## Earth Engine budget
Probe cost on a few hundred hectares first; run the full sample fetch from 2026-12-01 (monthly quota reset).
