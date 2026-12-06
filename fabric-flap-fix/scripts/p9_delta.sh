#!/bin/bash
# Are port-9 uncorrectable codewords / faults ACTIVELY climbing under load? T0 vs T1 over 60s.
OUT="${OUT:-/tmp/p9_delta.log}"
: > "$OUT"
CARDS="19 1a 43 44 b3 b4 cc cd"
grab() { # $1=card  -> "tog lf rf cwun cwcor serint serexp" for port 9
  hl-smi -n stats -i 0000:$1:00.0 2>/dev/null | awk '
    $0 ~ "^port +9:$" {f=1; next} /^port +[0-9]+:$/ {f=0}
    f&&/pcs_link_toggles/{t=$2} f&&/pcs_local_faults/{l=$2} f&&/pcs_remote_faults/{r=$2}
    f&&/cw_uncorrect_accum/{cu=$2} f&&/cw_corrected_accum/{cc=$2}
    f&&/post_FEC_SER_int/{si=$2} f&&/post_FEC_SER_exp/{se=$2}
    END{print t+0,l+0,r+0,cu+0,cc+0,si+0,se+0}'
}
declare -A T0
echo "=== T0 $(date +%H:%M:%S) ===" >>"$OUT"
for b in $CARDS; do T0[$b]=$(grab $b); echo "card $b p9: ${T0[$b]}" >>"$OUT"; done
sleep 60
echo "=== T1 (+60s) $(date +%H:%M:%S) ===" >>"$OUT"
printf "%-4s %8s %8s %8s %10s %12s %s\n" card dTog dLfault dRfault dCWUNCOR dCWcorr "postSER(int,exp)" >>"$OUT"
for b in $CARDS; do
  n=$(grab $b)
  read t0 l0 r0 cu0 cc0 si0 se0 <<<"${T0[$b]}"
  read t1 l1 r1 cu1 cc1 si1 se1 <<<"$n"
  printf "%-4s %8s %8s %8s %10s %12s   %s,%s\n" "$b" "$((t1-t0))" "$((l1-l0))" "$((r1-r0))" "$((cu1-cu0))" "$((cc1-cc0))" "$si1" "$se1" >>"$OUT"
done
echo "P9DELTA_DONE" >>"$OUT"
