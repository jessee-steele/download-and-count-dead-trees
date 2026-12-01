# Classifying dead-tree change between two NAIP years: the count-dependent noise rule

This document defines how a hectare is classed as **increased**, **stable** or **decreased** in dead trees between
two NAIP years (Oregon, 2012 → 2022), and why. This is the default rule in `analysis/or_nirv_change_classes.py`
(`--tree_rules model`). Fixed margins (±2, ±5, ±10, ±20 dead trees/ha) are kept as sensitivity checks.

## 1. Problem

Each NAIP year gives a model-estimated count of dead trees per hectare, n̂. The observed change Δ = n̂₂₀₂₂ − n̂₂₀₁₂
mixes real change with detection error from both years. A fixed margin (e.g. ±5) treats every hectare alike.
But the detector's error grows with the number of dead trees, so a fixed margin:

- is about right only near one dead tree per hectare;
- is too lenient for denser hectares, where model noise alone produces changes of ±10–50.

The rule therefore calls a change real only when it is larger than the change expected from detection error alone,
given how many dead trees the hectare has.

## 2. Per-hectare detection error

**Data.** The 137 labelled test images (256 m × 256 m at 1 m; none used in training any of the five models) are
scored with the production ensemble:

- mean heatmap of the five split models;
- peak threshold 0.35, minimum peak distance 1 px.

Each image is cut into 100 m × 100 m cells from its top-left corner. The 4 full cells per image are kept; cells with
any no-data pixel are dropped. This gives **546 test hectares**. In each cell:

- labelled dead trees: n;
- predicted dead trees: n̂;
- error: e = n̂ − n.

Script: `evaluation/per_patch_ensemble.py` → `evaluation/per_ha_ensemble_md1_6m.csv`. The cells are local to each
image, not the map's 100 m grid. Counts per cell do not depend on the 6 m matching distance.

**Error by number of dead trees.** Hectares are binned by labelled count. For each bin:

| Labelled n | Hectares | Mean n | Bias (mean e) | SD(e) |
|---|---|---|---|---|
| 0 | 148 | 0.0 | +0.20 | 0.65 |
| 1–2 | 118 | 1.4 | +0.18 | 2.28 |
| 3–5 | 87 | 3.8 | −0.03 | 3.13 |
| 6–10 | 54 | 7.7 | −0.35 | 4.10 |
| 11–20 | 57 | 14.9 | −0.19 | 8.27 |
| 21–40 | 41 | 29.2 | +1.49 | 11.46 |
| 41–80 | 24 | 60.4 | −2.21 | 26.18 |
| ≥ 81 | 17 | 121.3 | −18.76 | 52.97 |

The bias is small up to about 80 dead trees/ha. The spread grows steadily with n.

**Error model.** The SD of the error is modelled as

  SD(n) = √( s₀² + φ·n + (c·n)² )

The three terms are:

- **s₀:** a floor, mostly false detections in hectares with no dead trees;
- **φ·n:** a Poisson-like term, from random misses and false detections;
- **(c·n)²:** a proportional term, from errors that scale with density (e.g. crowding, merged crowns).

The model is fitted to the eight bin SDs by least squares on log SD, weighting each bin by √(hectares), so the
well-sampled low-count bins are not swamped by the few dense hectares. Fit (`fit_error_model` in
`or_nirv_change_classes.py`):

  **s₀ = 0.66, φ = 2.40, c = 0.335**

Fitted SD by bin: 0.66, 2.02, 3.36, 5.07, 7.82, 12.9, 23.6, 44.1. These match the observed values within about
20%, except the top bin (44 vs 53, from only 17 hectares). A simpler two-term model √(s₀² + (c·n)²) underfit
counts of 1–5 and overfit counts above 20 by about 50%, so the Poisson-like term is needed.

## 3. Noise range of a change

For a hectare with the same true count n in both years, and independent errors in the two years:

  SD(Δ) = √( SD(n)² + SD(n)² ) = √2 · SD(n)

The true count is unknown, so n is estimated by the mean of the two observed counts, n̄ = (n̂₂₀₁₂ + n̂₂₀₂₂) / 2.
The change is classed at the two-sided 95% level (z = 1.96):

- **increased:** Δ > +1.96 · √2 · SD(n̄)
- **decreased:** Δ < −1.96 · √2 · SD(n̄)
- **stable:** otherwise

Resulting thresholds |Δ|:

| n̄ (dead trees/ha) | 0 | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| Threshold | 1.8 | 4.8 | 6.6 | 10.8 | 16.5 | 26.8 | 55.5 | 102 |

The rule is a per-hectare z-test of the difference between two noisy counts. It is not corrected for multiple
testing: it is meant to classify hectares, not to test whether any hectare changed.

## 4. Assumptions and limitations

1. **Independent errors in the two years.** The 2012 and 2022 images differ (sensor, sun angle, phenology, flight
   date), so errors are treated as independent. If the detector makes the same mistake at the same place in both
   years, the real noise of Δ is smaller than √2·SD(n), and the rule is conservative.
2. **Label noise counts as model error.** Errors are measured against human labels, which have their own mistakes.
   SD(n) therefore overstates the model's error, which is also conservative.
3. **Representativeness.** The 137 test images come from several states and years (2009–2023). The error model
   is applied unchanged to Oregon 2012 and 2022 imagery. Error may differ by sensor generation and region. Oregon
   2012 imagery is among the oldest used.
4. **Dense hectares are uncertain.** Only 17 test hectares have more than 80 dead trees, and the model
   undercounts them by about 19 on average. Above about 80 the threshold rests on few data and the bias is not
   modelled. Few Oregon hectares are that dense.
5. **n̄ is estimated from noisy counts.** Using the observed mean instead of the true count makes the threshold
   slightly larger after large real changes (n̄ includes the new trees). That makes the rule a little stricter for
   big increases, which only matters at the margin.
6. **Two years only.** Δ uses 2012 and 2022. The intermediate years (2014, 2016, 2020) are plotted but do not enter
   the classification.
7. **No spatial pooling.** Each hectare is tested alone. Aggregating to 1 km (`or_1km_stable_nirv.py`) lowers the
   relative noise considerably, so the 1 km analysis uses its own fixed margin.

## 5. How the rule compares with fixed margins (Oregon, forest hectares, NIRv change ±0.03)

Share of each NIRv change class in which dead trees increased:

| NIRv class | ±2 | ±5 | ±10 | ±20 | Noise rule |
|---|---|---|---|---|---|
| Stable (6.73 M ha) | 37% | 23% | 12% | 5% | 7% |
| Decreased (1.34 M ha) | 59% | 50% | 42% | 33% | 34% |
| Increased (1.21 M ha) | 26% | 14% | 8% | 3% | 5% |

- For most hectares the noise rule behaves like about ±20. Near zero it is more lenient (±1.8–4.8).
- Every group keeps the same direction under every rule: increased rises, stable stays flat, decreased falls.
- Full tables and figures: `/scratch/rxv7nr/naip_pc/_analysis/or_timeseries/DEAD_TREE_MARGIN.md` and
  `or_tree_margin_sensitivity_forest1985_summer_m0p03_ggplot.png`.

## 6. Reproducing

```bash
# per-hectare test errors (CPU, cached heatmaps)
sbatch --account=ecors --partition=standard evaluation/per_patch_ensemble.sbatch
# classes with the noise rule (default) and the fixed-margin sensitivity runs
sbatch analysis/or_nirv_change_classes.sbatch                                  # --tree_rules model
sbatch analysis/or_nirv_change_classes.sbatch --tree_rules 2,5,10,20,model --no_hist
# figures (R 4.5, ggplot2), run in /scratch/rxv7nr/naip_pc/_analysis/or_timeseries
Rscript analysis/or_nirv_change_classes.R           # or_nirv_change_classes_forest1985_summer_m0p03_tmodel.csv
Rscript analysis/or_tree_margin_sensitivity.R       # or_tree_margin_sensitivity_forest1985_summer_m0p03.csv
```

The fitted parameters and the threshold table are printed in the job log of every run (`logs/analysis/nirv_classes_<job>.out`).
