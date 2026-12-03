# Personal settings for the pipeline. Copy this file to pipeline_config.local.sh (same folder)
# and edit it; pipeline_config.local.sh is not tracked by git. Anything set in pipeline_config.sh
# can be overridden here.

ACCOUNT="my_allocation"                    # Rivanna allocation to charge (required)
# NAIP_ROOT="/scratch/$USER/naip_pc"       # where tiles, inference outputs and maps are written
# MAIL_USER="$USER@virginia.edu"           # SLURM end/fail e-mails

# Environments, if you did not build them in the default place (envs/ of this repo)
# INF_ENV="$HOME/conda-envs/tree_detection"
# ENV_DIR="$HOME/envs/naip_pc"
# EE_ENV="$HOME/envs/naip"

# Model weights, if not in download_naip_from_pc/pipeline/models/spe500/
# MODELS_DIR="/path/to/spe500"

# Earth Engine (step 00 only: NLCD forest / land-cover masks). Needs your own Google Cloud project
# registered for Earth Engine and a service-account key file (keep it outside the repo or in keys/).
# EE_PROJECT="my-ee-project"
# EE_SERVICE_ACCOUNT="name@my-ee-project.iam.gserviceaccount.com"
# EE_KEY="$HOME/keys/my-ee-project-key.json"
