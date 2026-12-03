# Dead trees per hectare from NAIP imagery

Maps standing dead trees across US forests from 1 m NAIP aerial imagery on UVA's Rivanna cluster:

1. NAIP tiles from Microsoft Planetary Computer (or tiles you already have),
2. an ensemble of 5 tree-detection models (VGG heatmap + peak finding) on GPU,
3. detections counted per 100 m cell (1 ha, EPSG:5070), state maps merged and aggregated to 1 and 5 km,
4. optionally, Landsat NIRv/SAVI per hectare matched to the NAIP flight dates.

Everything heavy runs as SLURM jobs through one script, `download_naip_from_pc/pipeline/submit.sh`.
The step-by-step reference is [`download_naip_from_pc/pipeline/README.md`](download_naip_from_pc/pipeline/README.md).

## Repository layout

| Folder | What it is |
|---|---|
| `download_naip_from_pc/pipeline/` | **The workflow**: step scripts, job files, `submit.sh`, settings (`pipeline_config.sh`) |
| `inference/` | Model code used by step 5 (from the tree-detection project, unchanged) and the ensemble config |
| `envs/` | Recipes for the Python environments and `setup_envs.sh` (the environments themselves are not in git) |
| `evaluation/` | Accuracy of the models on the labelled test images (needs the test data, not included) |
| `analysis/` | One-off studies and figures from the 2026 run; paths point at the author's data, **not portable** |
| `tools/`, `legacy/`, `download_naip_from_gee/` | Run-watching helpers, superseded code (the old Earth Engine downloader) |

## Setup on Rivanna (once)

```bash
git clone https://github.com/jessee-steele/download-and-count-dead-trees.git
cd download-and-count-dead-trees

# 1. Personal settings: your allocation (required), data folder, e-mail
cp download_naip_from_pc/pipeline/pipeline_config.local.example.sh download_naip_from_pc/pipeline/pipeline_config.local.sh
nano download_naip_from_pc/pipeline/pipeline_config.local.sh       # set ACCOUNT=...

# 2. Python environments (~15-30 min; run inside an interactive job, not on the login node)
ijob -A <allocation> -p standard -c 4 --mem=16G -t 2:00:00
bash envs/setup_envs.sh            # or only what you need: bash envs/setup_envs.sh tree_detection
exit

# 3. Model weights (see below)
```

**Model weights.** The five model files (`best.weights.h5`, 219 MB each, 1.1 GB in total) are not in
git; get them from the author. Put each one in its folder under
`download_naip_from_pc/pipeline/models/spe500/` (the folders, thresholds and checksums are already in
the repo):

```
download_naip_from_pc/pipeline/models/spe500/
  SHA256SUMS
  log_vgg_bs12_spe500_..._split1_frac1_FINETUNE_freeze0/best.weights.h5
  ...
  log_vgg_bs12_spe500_..._split5_frac1_FINETUNE_freeze0/best.weights.h5
```

If you received them as `spe500_weights.tar`: `tar xf spe500_weights.tar -C download_naip_from_pc/pipeline/models`.
Check them with `cd download_naip_from_pc/pipeline/models/spe500 && sha256sum -c SHA256SUMS`
(step 5 does the same check and refuses to run on a mismatch). To keep them elsewhere, set
`MODELS_DIR` in `pipeline_config.local.sh` to a folder with the same layout, including `SHA256SUMS`.

## Which steps do you need?

All commands run from `download_naip_from_pc/pipeline/`. `./submit.sh` without arguments prints every command.

| Your input | Run | Steps | Needs |
|---|---|---|---|
| **Nothing yet**: NAIP for whole states, downloaded from Planetary Computer | list state-years in `targets.csv` (see `targets.example.csv`), then `./submit.sh run` | 00 (NLCD forest mask) → 1 manifest → 2 download → 3 verify → 5 inference → 6 clip → 7 hectares, chained | Earth Engine credentials for step 00 (`EE_*` in `pipeline_config.local.sh`), or forest masks from the author in `$NAIP_ROOT/_reference/nlcd2008_forest/<ST>.tif` |
| **NAIP tiles you already have**, one GeoTIFF per DOQQ with the NAIP file name | `./submit.sh local ST YEAR /path/to/tiles` | 1b manifest from your folder → 5 → 6 → 7, chained | nothing else (no Earth Engine, no download) |
| **Other imagery** (renamed or mosaicked NAIP, other sensors) | not supported yet | | step 6 needs NAIP DOQQ names to avoid double counting in image overlaps |

After step 7, each state-year has `$NAIP_ROOT/<ST>_<YEAR>/hectares/hectares_<ST>_<YEAR>.tif`
(dead trees per hectare, plus coverage and flight-date bands). Multi-state maps, masks, 1/5 km
aggregates and Landsat are optional later steps (9-14, 12); their order is in the pipeline README.

**Requirements for your own tiles** (`./submit.sh local`; details in `01b_manifest_from_tiles.py`):
- GeoTIFF, **4 bands R, G, B, NIR, uint8**, **1 m** pixels, projected CRS (NAIP's UTM is fine).
  The models were trained on NAIP resampled to 1 m with point-sampled bilinear interpolation;
  resample 0.6 m / 0.3 m NAIP the same way first (`02_download_tiles.py` shows how).
- NAIP file names, e.g. `m_4111701_ne_11_060_20220825.tif` (a state prefix like `or_` is fine).
  The flight date is read from the name; `--dates dates.csv` (columns `file,acq_date`) overrides it.
- Files are linked, not copied, into `$NAIP_ROOT/<ST>_<YEAR>/tiles/`, so keep them where they are.
  Rejected files and the reason are listed in `$NAIP_ROOT/<ST>_<YEAR>/manifest_rejected.csv`.

**A first test.** Before a whole state, run a handful of tiles: put 3-5 tiles in a folder and
`./submit.sh local XX 2022 /path/to/folder` (`XX` is any 2-letter label). Check the logs in
`logs/pc/XX_2022/` and the map in `$NAIP_ROOT/XX_2022/hectares/`. `./submit.sh status` shows progress.

## Resources (2026 run)

- Storage: about 0.16 GB per 1 m NAIP tile; a state is 2,000-4,600 tiles (0.3-0.6 TB on /scratch).
  /scratch is purged after 90 days without access and is not backed up.
- Inference: one A100/A40/A6000 GPU per array task, 40 tiles per task, up to 8 tasks at once
  (`INF_MAX_CONCURRENT`, `CHUNK_SIZE` in `pipeline_config.sh`).
- Accuracy of the 5-model ensemble on 137 labelled test images (6 m matching distance):
  precision 0.76, recall 0.74, F1 0.75; dead trees per hectare R² 0.85 against the 1:1 line
  (`evaluation/`, `analysis/METHODS_dead_tree_change.md`).

## Settings

`download_naip_from_pc/pipeline/pipeline_config.sh` holds every setting with a default;
`pipeline_config.local.sh` (yours, not in git) overrides them. The ones you are most likely to set:

| Setting | Default | Meaning |
|---|---|---|
| `ACCOUNT` | none (required) | Rivanna allocation charged for the jobs |
| `NAIP_ROOT` | `/scratch/$USER/naip_pc` | all data and outputs |
| `MAIL_USER` | `$USER@virginia.edu` | SLURM end/fail e-mails |
| `INF_ENV`, `ENV_DIR`, `EE_ENV` | `envs/tree_detection`, `envs/naip_pc`, `envs/naip` | Python environments |
| `MODELS_DIR` | `download_naip_from_pc/pipeline/models/spe500` | model weights |
| `EE_PROJECT`, `EE_SERVICE_ACCOUNT`, `EE_KEY` | none | Earth Engine credentials (step 00 only) |

Job logs go to `logs/pc/<ST>_<YEAR>/` in this repo.
