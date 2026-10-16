#!/bin/sh
# Install the imx327_mipi driver through DKMS (run as root on the board, from
# this folder). DKMS rebuilds it for every new kernel. Needs the headers of
# the running kernel (linux-headers-$(uname -r)) and dkms.
#
# Never reload the module while vin_v4l2 is loaded (the board hangs): after
# installing, sync, power off and power-cycle the board.
set -e
cd "$(dirname "$0")"
VER=$(sed -n 's/^PACKAGE_VERSION="\(.*\)"/\1/p' dkms.conf)
dst=/usr/src/imx327-mipi-$VER
if dkms status "imx327-mipi/$VER" | grep -q .; then
	dkms remove "imx327-mipi/$VER" --all
fi
mkdir -p "$dst"
cp -r imx327_mipi.c Makefile dkms.conf bsp "$dst"/
dkms add "imx327-mipi/$VER"
dkms install "imx327-mipi/$VER" -k "$(uname -r)"
modinfo imx327_mipi | grep -E '^(filename|vermagic)'
sync
echo "Installed. Power off (systemctl poweroff), cut and restore the power."
