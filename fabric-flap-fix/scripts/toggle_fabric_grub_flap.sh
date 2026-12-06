#!/bin/bash
# Fabric Grub Flap - ON/OFF TOGGLE (desktop lever).
#
# Toggles the Gaudi-2 fabric-flap GRUB fix by adding/removing
#   habanalabs.nic_ports_mask=0x3FFEFF
# in /etc/default/grub's GRUB_CMDLINE_LINUX_DEFAULT, then running update-grub.
#
#   ON  = mask PRESENT  -> uncabled external port 8 disabled (root cause of the
#         port-9 flap storm is gone). This is the working/perfect state.
#   OFF = mask ABSENT   -> stock fabric, all external scale-out NIC ports enabled
#         (port-9 flap protection removed; needed only if you cable an external NIC).
#
# A REBOOT is required either way. The driver reconfig-throttle patch and the
# kernel reboot-guard (sysctl) are NOT touched - this lever is ONLY the GRUB mask.
# Every change backs up /etc/default/grub first.

export DISPLAY="${DISPLAY:-:0}"
GRUB=/etc/default/grub
MASK='habanalabs.nic_ports_mask=0x3FFEFF'
TITLE="Fabric Grub Flap - Toggle"

have_zenity() { command -v zenity >/dev/null 2>&1; }
say_info()  { have_zenity && zenity --info  --width=500 --title="$TITLE" --text="$1" || echo "$1"; }
say_err()   { have_zenity && zenity --error --width=500 --title="$TITLE" --text="$1" || echo "$1" >&2; }
ask()       { have_zenity && zenity --question --width=520 --title="$TITLE" --text="$1" || { echo "$1"; read -rp 'Proceed? [y/N] ' a; [ "$a" = y ]; }; }

if grep -q 'nic_ports_mask' "$GRUB"; then
  STATE=ON; ACTION=off
  CUR=$(grep '^GRUB_CMDLINE_LINUX_DEFAULT' "$GRUB")
  ask "Fabric-flap GRUB fix is currently <b>ON</b> (port-8 mask present - the working state).\n\nTurn it <b>OFF</b>?  This removes  $MASK  and re-enables all external scale-out NIC ports (stock fabric). The port-9 flap protection is removed - only do this if you are cabling an external NIC.\n\nCurrent:\n$CUR\n\n⚠ Reboot required to take effect." || exit 0
else
  STATE=OFF; ACTION=on
  ask "Fabric-flap GRUB fix is currently <b>OFF</b> (stock fabric).\n\nTurn it <b>ON</b>?  This adds  $MASK  to GRUB, disabling uncabled external port 8 - the root cause of the Gaudi-2 port-9 flap storm. This is the known-good / 'perfect' state.\n\n⚠ Reboot required to take effect." || exit 0
fi

TS=$(date +%Y%m%d_%H%M%S)
OUT=$(sudo -n bash -s "$ACTION" "$MASK" "$GRUB" <<'ROOT' 2>&1
set -e
ACTION="$1"; MASK="$2"; G="$3"
cp -a "$G" "$G.bak.flaptoggle.$(date +%Y%m%d_%H%M%S)"
if [ "$ACTION" = off ]; then
  sed -i -E 's/ ?habanalabs\.nic_ports_mask=0x[0-9A-Fa-f]+//g' "$G"
else
  grep -q 'nic_ports_mask' "$G" || \
    sed -i -E "s#^(GRUB_CMDLINE_LINUX_DEFAULT=\"[^\"]*)\"#\1 ${MASK}\"#" "$G"
fi
update-grub >/dev/null 2>&1
echo "New: $(grep '^GRUB_CMDLINE_LINUX_DEFAULT' "$G")"
ROOT
)
RC=$?

if [ $RC -eq 0 ]; then
  NEWSTATE=OFF; grep -q 'nic_ports_mask' "$GRUB" && NEWSTATE=ON
  say_info "✅  Fabric GRUB fix is now <b>$NEWSTATE</b>  (was $STATE).\n\n$OUT\n\nBackup: $GRUB.bak.flaptoggle.$TS\n\n⚠ REBOOT to apply  (sudo reboot)."
else
  say_err "❌  Failed (rc=$RC):\n\n$OUT\n\nGRUB unchanged or restore from $GRUB.bak.*  - no reboot needed."
fi
