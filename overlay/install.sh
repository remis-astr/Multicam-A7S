#!/bin/sh
# Compile and enable the IMX327 overlay (run as root on the board, from this
# folder). Needs cpp, device-tree-compiler and the headers of the running
# kernel. The previous .dtbo, if any, is kept as .bak (not loaded).
#
# Rescue if the board no longer boots: read the SD card on a PC and rename
# /boot/dtbo/cubie-a7s-imx327.dtbo, or pick the other kernel in U-Boot.
set -e
cd "$(dirname "$0")"
inc=/usr/src/linux-headers-$(uname -r)/include
out=/boot/dtbo/cubie-a7s-imx327.dtbo
tmp=$(mktemp)
cpp -nostdinc -undef -x assembler-with-cpp -I "$inc" cubie-a7s-imx327.dtso \
	| dtc -q -@ -I dts -O dtb -o "$tmp" -
[ -e "$out" ] && cp -a "$out" "$out.bak"
install -m 644 "$tmp" "$out"
rm -f "$tmp"
u-boot-update
grep -n fdtoverlays /boot/extlinux/extlinux.conf | head -2
sync
echo "Installed. Power off (systemctl poweroff), cut and restore the power."
