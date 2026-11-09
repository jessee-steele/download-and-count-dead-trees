# Dead-tree mapping (NAIP) — project guide

## Layout
- Code + sbatch scripts: ~/download-and-count-dead-trees  (this repo)
- Data: /scratch/rxv7nr/[subdirs]  — NOT backed up; never delete without asking
- Environment: `module load [..]` / `conda activate [env]`

## Rivanna rules
- Nothing heavy on the login node: all downloads, inference, aggregation go through `sbatch`
- SLURM account: [allocation]; partitions: [standard]
- Check job status with squeue/sacct; logs land in ~/claude_logs

## Workflow
1. Manifest per human-inputted state-year (NAIP tiles ∩ NLCD 2010 classes 41/42/43/90)
2. Download as job array → validate → status ledger -> parallelize downloads
3. Verify downloads are not failing
4. Inference → clip to tile extent (avoid overlap double-counting)
5. Hectare aggregation (EPSG:5070, 100 m grid), output GeoPackage of dead trees
6. Delete NAIP state-year combination off scratch after verified transfer

## Conventions
- Commit after each working change; never force-push
- Ask before changing model weights, outputs, or anything in /scratch
