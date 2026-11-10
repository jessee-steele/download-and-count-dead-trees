# Shared settings for the NAIP state-year pipeline. Sourced by submit.sh and jobs/*.sbatch.
# Edit here, not in the individual scripts. Values written ${VAR:-default} can be
# overridden for one command, e.g.  MAX_CONCURRENT=8 ./submit.sh download CO 2021

PIPELINE_DIR="$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline"

# Data root on scratch: <NAIP_ROOT>/<ST>_<YEAR>/{manifest.csv,tiles/,ledger/,...}
NAIP_ROOT="/scratch/rxv7nr/naip"

# Default list of state-years for "./submit.sh run"
TARGETS_FILE="$PIPELINE_DIR/targets.csv"

# SLURM
PARTITION="standard"
ACCOUNT="ecors"                # SLURM allocation (your default account)
LOG_ROOT="$HOME/download-and-count-dead-trees/claude_logs"   # logs go to $LOG_ROOT/<ST>_<YEAR>/
MAIL_USER="rxv7nr@virginia.edu"

# Python environment. The old venvs (download_naip_from_gee/env, env_naip) point at
# Python installs that no longer exist on Rivanna; this replaces them.
MODULES="gcc/14.2.0 python/3.13.11"
ENV_DIR="$HOME/download-and-count-dead-trees/envs/naip"
PYTHON="$ENV_DIR/bin/python"

# Downloads
SCALE=1                        # output pixel size (m)
RESAMPLING="bilinear"
CHUNK_SIZE=${CHUNK_SIZE:-40}                  # tiles per array task
MAX_CONCURRENT=${MAX_CONCURRENT:-4}               # tiles downloading at once (array tasks running at once)

# Earth Engine request budget. Project limits (checked 2026-11-09 via the Cloud quota API
# and the Earth Engine usage docs): 40 concurrent interactive requests per project,
# 6000 requests/min, 150 EECU-hours/month (noncommercial Community tier).
# Each array task gets EE_MAX_REQUESTS / MAX_CONCURRENT concurrent requests, so the
# total stays under the project limit whatever MAX_CONCURRENT is. 36 leaves headroom
# for a manifest or status query running at the same time.
EE_MAX_REQUESTS=${EE_MAX_REQUESTS:-36}
