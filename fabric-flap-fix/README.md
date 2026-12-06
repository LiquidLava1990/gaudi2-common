# Gaudi 2 fabric flap fix ("flap silencer")

Stops the port-9 link flap storm that collapses TP=8 serving on 8x Gaudi 2 (HL-225H) boxes with no external scale-out cables.

Tested on: 8x HL-225H on a UBB X12DPG-OA6-GD2 board, Ubuntu 26.04, kernel 6.8.12, habanalabs 1.24.0-1007 (patch) and 1.24.2-481 (mask), firmware fw-62.6.2-sec-11.

## The problem

Under a live TP=8 serve, one card's internal port 9 dropped about 7 times per second (about 146 "Port 9" dmesg lines per minute). Every drop stalls the all-reduce, so throughput sawtoothed between 0 and 262 tok/s. In the worst case a NULL dereference in the port-status interrupt handler rebooted the whole box. At idle the flap stays below the logging threshold, so it looks harmless until the cards are under load.

## Why it happens (read from the driver source)

1. External port 8 (scale-out, uncabled, so DOWN on every card) shares MAC macro 4 with internal port 9 (scale-up mesh).
2. On Gaudi 2, `check_pcs_link()` reconfigures a DOWN port about every 5 seconds, forever. Gaudi 3 backs off; Gaudi 2 does not.
3. Each reconfig PHY-resets port 8, and `port_9_reinit()` then toggles port 9 (driver comment and Habana bug SW-42306).
4. So a port that can never train keeps knocking over a port the TP=8 all-reduce depends on. Under load the toggles pile up into a storm.

The flap concentrated on the socket-0 bank (OAM 0 to 3). Reseating and tray swaps never cleared it, so the fix is in software.

## The fix: three pieces

| # | Piece | What it does | Required? |
|---|---|---|---|
| 1 | GRUB mask `habanalabs.nic_ports_mask=0x3FFEFF` | Never brings up port 8, so nothing reconfigures it and port 9 stays quiet | **Yes. This alone removes the root cause.** |
| 2 | Cable-aware driver patch (`patches/gaudi2-cable-aware-reconfig-backoff.patch`) | A DOWN external port gets a burst of 4 reconfigs (so a freshly cabled NIC still trains), then backs off to one try every 5 minutes. Internal ports and trained externals are untouched. | Optional. Protects any other uncabled external port. |
| 3 | Reboot guard (`scripts/99-softlockup.conf`) | `kernel.panic=300`, `softlockup_panic=0`, `watchdog_thresh=30`: the box rides out a residual flap instead of rebooting | Recommended safety net |

### Mask math

All ports = `0x3FFFFF` (ports 0 to 21). `0x3FFEFF` clears only bit 8, so port 8 is off and every other port (the whole internal mesh, plus any external you cable later) stays on. If your uncabled externals are different ports, clear their bits instead.

The mask must go on the kernel command line. A `modprobe.d` option lost a race with udev and module loading and did not apply.

## Install

### 1. GRUB mask

```bash
sudo cp -a /etc/default/grub /etc/default/grub.bak.$(date +%Y%m%d_%H%M%S)
sudo sed -i -E 's#^(GRUB_CMDLINE_LINUX_DEFAULT="[^"]*)"#\1 habanalabs.nic_ports_mask=0x3FFEFF"#' /etc/default/grub
sudo update-grub && sudo reboot
grep -o 'nic_ports_mask=0x[0-9A-Fa-f]*' /proc/cmdline   # expect 0x3FFEFF
```

Or run `scripts/toggle_fabric_grub_flap.sh` (a desktop on/off lever with zenity dialogs; it backs up GRUB every time and needs a reboot).

### 2. Driver patch (optional)

```bash
S=/usr/src/habanalabs-<version>/drivers/net/ethernet/intel/hbl_cn/gaudi2
cd /usr/src/habanalabs-<version>
sudo cp $S/gaudi2_cn_phy.c $S/gaudi2_cn_phy.c.pre_cableaware
sudo cp $S/gaudi2_cn.h $S/gaudi2_cn.h.pre_cableaware
sudo patch -p1 < gaudi2-cable-aware-reconfig-backoff.patch
sudo dkms build   -m habanalabs -v <version> --force
sudo dkms install -m habanalabs -v <version> --force
sudo reboot
modinfo habanalabs_cn | grep filename   # must be .../updates/dkms/...
```

The patch was written against 1.24.0-1007. A driver update replaces the source tree, so re-apply it after every habanalabs upgrade.

### 3. Reboot guard

```bash
sudo cp scripts/99-softlockup.conf /etc/sysctl.d/ && sudo sysctl --system
```

## Verify

```bash
bash scripts/fab_dump.sh     # idle: toggles, faults and codeword counters for ports 8, 9, 10 on all cards
# start a TP=8 serve under load, then:
bash scripts/p9_delta.sh     # 60 s per-card delta of port-9 toggles and faults (log in $OUT, default /tmp/p9_delta.log)
```

Set `CARDS` in both scripts to your PCI bus ids (`hl-smi -L`).

Success: port-9 toggles stay near idle levels on every card under load, and throughput stops sawtoothing. If a card still storms with the mask on, its port 9 is marginal by itself: that is mechanical (reseat the OAM, check standoff flatness).

## Revert

- Mask: run the toggle script, or delete `habanalabs.nic_ports_mask=0x3FFEFF` from GRUB, `update-grub`, reboot. Do this only if you are cabling external NICs.
- Driver patch: copy the `.pre_cableaware` files back, `dkms build` and `install --force`, reboot.
- Reboot guard: `sudo rm /etc/sysctl.d/99-softlockup.conf && sudo sysctl --system`.

## What we tried that is not needed

- Fixed SerDes taps (`phy_force_first_tx_taps_cfg=1`): about a no-op in A/B; the mask alone settled the fabric.
- `nic_pcs_fail_threshold` 8 to 30: applies to Gaudi 1 only, no effect on Gaudi 2 (Gaudi 2 retrain uses `retry_cnt` and `NIC_PHY_PCS_LINK_DOWN_TH_S`).
- A first, blunter patch that skipped every reconfig of a down external port: it worked, but a NIC cabled after boot would never train. The cable-aware version above replaced it.
