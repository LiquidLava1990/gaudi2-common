#!/bin/bash
# Dump key fabric integrity/flap counters for ports 8,9,10 across all 8 cards.
CARDS="19 1a 43 44 b3 b4 cc cd"
printf "%-4s %-4s %8s %6s %6s %11s %11s %7s %5s\n" card port toggles lfault rfault cw_uncor cw_corr postSER link
for b in $CARDS; do
  st=$(hl-smi -n stats -i 0000:$b:00.0 2>/dev/null)
  lk=$(hl-smi -n link  -i 0000:$b:00.0 2>/dev/null)
  for p in 8 9 10; do
    read t l r cu cc pf < <(echo "$st" | awk -v p="$p" '
      $0 ~ "^port +" p ":$" {f=1; next}
      /^port +[0-9]+:$/ {f=0}
      f && /pcs_link_toggles/   {t=$2}
      f && /pcs_local_faults/   {l=$2}
      f && /pcs_remote_faults/  {r=$2}
      f && /cw_uncorrect_accum/  {cu=$2}
      f && /cw_corrected_accum/  {cc=$2}
      f && /post_FEC_SER_int/    {pf=$2}
      END {print t+0, l+0, r+0, cu+0, cc+0, pf+0}')
    link=$(echo "$lk" | awk -v p="$p" '$1=="port" && $2==p":"{print $3}')
    printf "%-4s %-4s %8s %6s %6s %11s %11s %7s %5s\n" "$b" "$p" "$t" "$l" "$r" "$cu" "$cc" "$pf" "$link"
  done
done
