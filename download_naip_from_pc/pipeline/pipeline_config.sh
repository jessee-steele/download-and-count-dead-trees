# Shared settings for the Planetary Computer (PC) NAIP state-year pipeline.
# Sourced by submit.sh and jobs/*.sbatch. Separate from the Earth Engine pipeline
# (download_naip_from_gee/pipeline): different data root, env, logs and job names.
# Values written ${VAR:-default} can be overridden for one command, e.g.
#   MAX_CONCURRENT=8 ./submit.sh download CO 2021

PIPELINE_DIR="$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline"

# Data root on scratch: <NAIP_ROOT>/<ST>_<YEAR>/{manifest.csv,tiles/,ledger/,...}
# and <NAIP_ROOT>/_reference/nlcd2008_forest/<ST>.tif
NAIP_ROOT="/scratch/rxv7nr/naip_pc"

# Default list of state-years for "./submit.sh run"
TARGETS_FILE="$PIPELINE_DIR/targets.csv"

# SLURM. Job names start with pcnaip_ so this pipeline and the EE pipeline never
# mistake each other's jobs (each runs one download array at a time, independently).
JOB_PREFIX="pcnaip"
PARTITION="standard"
ACCOUNT="ecors"
LOG_ROOT="$HOME/download-and-count-dead-trees/claude_logs/pc"   # logs go to $LOG_ROOT/<ST>_<YEAR>/
MAIL_USER="rxv7nr@virginia.edu"

# Python environments
MODULES="gcc/14.2.0 python/3.13.11"
ENV_DIR="$HOME/download-and-count-dead-trees/envs/naip_pc"
PYTHON="$ENV_DIR/bin/python"
# Used only for the one-time NLCD 2008 mask export from Earth Engine (read-only use of that env)
EE_PYTHON="$HOME/download-and-count-dead-trees/envs/naip/bin/python"

# Manifest
MIN_FOREST_FRAC=${MIN_FOREST_FRAC:-0.10}   # NLCD 2008 forest fraction needed to download a tile (0 = any forest pixel)

# Downloads
SCALE=1                                    # output pixel size (m), regardless of native resolution
RESAMPLING="ee_bilinear"                   # point-sampled bilinear, matches Earth Engine (GDAL bilinear smooths; see 02_download_tiles.py)
CHUNK_SIZE=${CHUNK_SIZE:-40}               # tiles per array task
MAX_CONCURRENT=${MAX_CONCURRENT:-4}        # array tasks running at once (no EE quota; limited by bandwidth/CPU)
TASK_CPUS=4                                # resampling threads per task
CONNECTIONS=${CONNECTIONS:-8}              # parallel HTTP range requests per tile (1 connection gets only ~1-11 MB/s)

# Inference (step 5): ensemble tree detection on GPU, ~/conda-envs/tree-detection-py311 (read-only use)
INF_PYTHON="$HOME/conda-envs/tree-detection-py311/bin/python"
INF_MODULES="gcc/11.4.0 openmpi/4.1.4"     # same modules as us-tree-detection-geo-share/myjob_inference.slurm
INF_PARTITION="gpu"
INF_CONSTRAINT="a100|a40|a6000"
INF_MAX_CONCURRENT=${INF_MAX_CONCURRENT:-4}   # GPU array tasks running at once
