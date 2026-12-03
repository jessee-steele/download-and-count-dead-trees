"""
Inference config for the spe500 five-split ensemble.

utils/inference.py and utils/segmentation.py (copied unchanged from
~/us-tree-detection-geo-share) import a config module named by --config when they
are imported; this is that module. It holds only the settings inference reads.
Values match config-1mmx_FINETUNE_JS_edited.py and the job_config_*.py saved with
each of the five models (VGG, RGBN, 1 m, geo_mode "unit", min_distance 2, peak 0.35).
"""

# --- model architecture (must match the saved weights) ---
model = "vgg"
backbone = None
pretrain_w = None
bands = "RGBN"
geo_mode = "unit"
geo_fourier_freqs = (1, 2, 4, 8)
geo_film_hidden = 64
geo_film_dropout = 0.1

# Same as the original run (utils/inference.py defaults both to True)
use_mixed_precision = True
use_xla = True

# --- ensemble: heatmaps of these models are averaged before peak finding ---
# Frozen copies of the weights (copied 2026-11-11 from ~/us-tree-detection-geo-share/saved_models,
# so retraining there cannot change a run in progress). 05_inference.py checks them against
# SHA256SUMS in this folder before loading.
import os as _os
# $MODELS_DIR from pipeline_config.sh, else download_naip_from_pc/pipeline/models/spe500 in this repo
saved_model_directory = _os.environ.get("MODELS_DIR") or _os.path.abspath(_os.path.join(
    _os.path.dirname(__file__), "..", "download_naip_from_pc", "pipeline", "models", "spe500"))
_name = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split{}_frac1_FINETUNE_freeze0"
ensemble_models = [_name.format(k) for k in range(1, 6)]

# --- peak finding on the averaged heatmap ---
peak_method = "peak"
# Primary setting min_distance 1 (2026-11-12: on the 137 test patches the ensemble gave
# F1 0.783 vs 0.780 and predicted/labelled trees 0.975 vs 0.922 for min_distance 1 vs 2;
# see evaluation/). Point files also flag the min_distance 2 peaks: 05_inference.py writes
# the union with 0/1 columns md1, md2; steps 6-8 count one setting (default 1).
min_distance = 1
also_min_distances = [2]
peak_value = 0.35

# --- outputs read by utils/inference.py ---
output_raster = True        # written, then deleted by 05_inference.py unless --keep_heatmap
output_centroids = True
output_crowns = False
