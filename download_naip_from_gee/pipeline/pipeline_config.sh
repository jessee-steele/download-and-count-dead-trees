# Shared settings for the NAIP state-year pipeline. Sourced by submit.sh and jobs/*.sbatch.
# Edit here, not in the individual scripts.

PIPELINE_DIR="$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline"

# Data root on scratch: <NAIP_ROOT>/<ST>_<YEAR>/{manifest.csv,tiles/,ledger/,...}
NAIP_ROOT="/scratch/rxv7nr/naip"

# SLURM
PARTITION="standard"
ACCOUNT=""                     # SLURM allocation; empty = your default account
LOG_DIR="$HOME/download-and-count-dead-trees/claude_logs"
MAIL_USER="rxv7nr@virginia.edu"

# Python environment. The old venvs (download_naip_from_gee/env, env_naip) point at
# Python installs that no longer exist on Rivanna; this replaces them.
MODULES="gcc/14.2.0 python/3.13.11"
ENV_DIR="$HOME/download-and-count-dead-trees/envs/naip"
PYTHON="$ENV_DIR/bin/python"

# Downloads
SCALE=1                        # output pixel size (m)
RESAMPLING="bilinear"
CHUNK_SIZE=40                  # tiles per array task
MAX_CONCURRENT=4               # array tasks running at once (Earth Engine rate limits)
