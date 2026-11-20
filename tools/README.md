# Run-watching helpers (not part of the workflow)

- `monitor.sh` — polls SLURM for the NAIP pipeline (`pcnaip_*` jobs): reports failed jobs, finished
  hectare maps, idle queues and scratch use; writes counts to `logs/pc/_run_notes/overnight_monitor.log`.
  Its list of already-reported jobs is hard-coded for the 2026 run.
- `monitor_landsat.sh [START] [MIN_START]` — the same for step 12 (Landsat) jobs: failed tasks
  (optionally only those that started after MIN_START), finished merges, idle queue; exits when no
  Landsat job is left.
Both print one line per event (used with Claude Code's Monitor); they submit nothing.
