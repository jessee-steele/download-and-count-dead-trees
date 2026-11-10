#!/bin/bash
#SBATCH --job-name=pcnaip_dispatch
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
# Submitted by "submit.sh run" to run after the last new manifest job. It reruns
# "submit.sh run" in downloads-only mode, which submits download arrays for every
# listed state-year that now has a manifest. Requires: TARGETS

set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
echo "PC dispatch for $TARGETS on $(hostname) at $(date)"
"$PIPELINE_DIR/submit.sh" run "$TARGETS" --downloads-only
