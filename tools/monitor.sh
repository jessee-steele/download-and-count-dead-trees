#!/bin/bash
# Pipeline watch: emits PROBLEM / HECTARES DONE / running-dropped / SCRATCH HIGH lines; logs counts.
LOG=~/download-and-count-dead-trees/logs/pc/_run_notes/overnight_monitor.log
start=2026-11-11T18:00:00; seen="|22841348|pcnaip_clip_ID_2023|CANCELLED by 15740505|0:0||22841349|pcnaip_hectares_ID_2023|CANCELLED by 15740505|0:0||22880331|pcnaip_state_boundaries|FAILED|1:0||22880537|pcnaip_state_boundaries|FAILED|1:0||22841354|pcnaip_hectares_WA_2023|COMPLETED||22841357_86|pcnaip_inference_MT_2023|NODE_FAIL|1:0||22841359|pcnaip_hectares_MT_2023|COMPLETED||22841364|pcnaip_hectares_AZ_2023|COMPLETED||22841369|pcnaip_hectares_CA_2022|COMPLETED||22841374|pcnaip_hectares_OR_2022|COMPLETED||22841379|pcnaip_hectares_NV_2022|COMPLETED||22841461_0|pcnaip_download_OR_2012|FAILED|1:0||22841461_1|pcnaip_download_OR_2012|FAILED|1:0||22841461_11|pcnaip_download_OR_2012|FAILED|1:0||22841384|pcnaip_hectares_WY_2022|COMPLETED||22841431|pcnaip_hectares_NM_2022|COMPLETED||22841436|pcnaip_hectares_UT_2021|COMPLETED||22841460|pcnaip_hectares_OR_2011|COMPLETED||22841467|pcnaip_verify_OR_2014|FAILED|1:0||22841466_0|pcnaip_download_OR_2014|FAILED|1:0||22841466_24|pcnaip_download_OR_2014|FAILED|1:0||22841466_25|pcnaip_download_OR_2014|FAILED|1:0||22841466_48|pcnaip_download_OR_2014|FAILED|1:0|"; last=8; i=0; warned=""
while true; do
  n=$(squeue -u rxv7nr -h -t R -o "%j" | grep -c pcnaip); np=$(squeue -u rxv7nr -h -t PD -r -o "%j %r" | grep pcnaip | grep -vc Dependency)
  echo "$(date '+%F %H:%M') running=$n pending_eligible=$np" >> $LOG
  if [ "$n" = 0 ] && [ "$last" != 0 ]; then echo "$(date +%H:%M) running pcnaip tasks dropped to 0"; fi
  if [ "$n" != 0 ] && [ "$last" = 0 ]; then echo "$(date +%H:%M) pcnaip tasks running again: $n"; fi
  last=$n
  if [ $((i % 5)) = 0 ] && [ -z "$warned" ]; then
    v=$(hdquota 2>/dev/null | awk '/^Scratch/{print ($6=="TB") ? $5 : 0}')
    echo "$(date '+%F %H:%M') scratch_TB=$v" >> $LOG
    awk -v v="${v:-0}" 'BEGIN{exit !(v+0>9)}' && { echo "SCRATCH HIGH: $v TB used of 10 TB"; warned=1; }
  fi
  i=$((i+1))
  out=$(sacct -u rxv7nr -S "$start" -X -n -P -o JobID,JobName,State,ExitCode 2>/dev/null | grep pcnaip | grep -Ev "COMPLETED|RUNNING|PENDING" || true)
  while IFS= read -r l; do [ -z "$l" ] && continue; case "$seen" in *"|$l|"*) ;; *) echo "PROBLEM: $l"; seen="$seen|$l|";; esac; done <<<"$out"
  h=$(sacct -u rxv7nr -S 2026-11-12T10:20:00 -X -n -P -o JobID,JobName,State 2>/dev/null | grep pcnaip_hectares | grep COMPLETED || true)
  while IFS= read -r l; do [ -z "$l" ] && continue; case "$seen" in *"|$l|"*) ;; *) echo "HECTARES DONE: $l"; seen="$seen|$l|";; esac; done <<<"$h"
  sleep 120
done
