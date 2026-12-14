#!/bin/sh
# Install or update Multicam on the board (run as root from this folder, after
# copying it to the board). Code in /opt/minicam, photos in /photos, timelapse
# sessions in /timelapse, state in
# /var/lib/minicam, service minicam-api (user radxa, port 8000).
set -e
cd "$(dirname "$0")"
install -d -o radxa -g radxa /opt/minicam /photos /timelapse /var/lib/minicam
cp -r opt/minicam/. /opt/minicam/
# Hardware H.264 encoder of the A733 (night videos): Allwinner Cedarc 2.0 from
# the Radxa repository (the 3.0 library cannot create the encoder); without it
# the videos are encoded by x264.
apt-get install -y libcedarc-dev-2.0.0-arm64 >/dev/null 2>&1 || echo "libcedarc 2.0 absente : vidéos en x264"
# Halide preview rendering (libhalide19-dev); without it the preview uses numpy.
if [ -d /usr/include/halide19 ]; then sh /opt/minicam/native/build.sh; fi
chown -R radxa:radxa /opt/minicam
# Plate-solving service (Rust, Skyshot Solver): built as radxa when Rust is
# installed (~/.cargo), in a 1.8 GB unit (rustc peaks at 1.4 GB) so minicam-api keeps its memory.
# The index is installed apart: /usr/local/sbin/minicam-platesolve-index.
if [ -x /home/radxa/.cargo/bin/cargo ]; then
	systemd-run --quiet --wait --collect --uid=radxa -p MemoryMax=1800M \
		-E HOME=/home/radxa sh /opt/minicam/native/platesolve/build.sh \
		|| echo "service de plate solving non construit"
fi
install -m 755 system/minicam-platesolve-index /usr/local/sbin/minicam-platesolve-index
install -m 644 etc/systemd/system/minicam-platesolve.socket /etc/systemd/system/
install -m 644 etc/systemd/system/minicam-platesolve.service /etc/systemd/system/
install -m 644 etc/systemd/system/minicam-api.service /etc/systemd/system/
# Limited root rights for the service: poweroff, clock, sensor overlay and orientation, guiding relay, role (sudo), LED (udev).
install -m 755 system/minicam-settime /usr/local/sbin/minicam-settime
install -m 755 system/minicam-select-sensor /usr/local/sbin/minicam-select-sensor
install -m 755 system/minicam-sensor-flip /usr/local/sbin/minicam-sensor-flip
install -m 755 system/minicam-guide-relay /usr/local/sbin/minicam-guide-relay
# Guiding-camera role (page Système, minicam-role): guider on port 8080 (OnStep
# over USB serial: pyserial), Wi-Fi client of MULTICAM or own access point.
# The role itself is left as it is: main camera unless chosen.
install -m 755 system/minicam-role /usr/local/sbin/minicam-role
install -m 755 system/minicam-guide-wifi /usr/local/sbin/minicam-guide-wifi
install -d /etc/minicam
install -m 600 system/guide/guide-wpa.conf /etc/minicam/guide-wpa.conf
install -m 600 system/guide/multicam-guide.conf /etc/hostapd/multicam-guide.conf
install -m 644 etc/systemd/system/minicam-guider.service /etc/systemd/system/
install -m 644 etc/systemd/system/minicam-guide-wifi.service /etc/systemd/system/
apt-get install -y python3-serial >/dev/null 2>&1 || echo "pyserial absent : pas de rôle caméra de guidage"
# nft for the guiding relay (service nftables left disabled: its default file flushes the ruleset).
apt-get install -y nftables >/dev/null 2>&1 || echo "nftables absent : pas de relais de guidage"
visudo -cf system/minicam.sudoers
install -m 440 system/minicam.sudoers /etc/sudoers.d/minicam
# Sensor link at 891 Mbit/s (applied at the next boot; set now if idle).
install -m 644 system/imx327-mipi.conf /etc/modprobe.d/imx327-mipi.conf
echo 1 > /sys/module/imx327_mipi/parameters/mipi_891 2>/dev/null || true
install -m 644 system/imx585-mipi.conf /etc/modprobe.d/imx585-mipi.conf
echo 4 > /sys/module/imx585_mipi/parameters/lanes 2>/dev/null || true
install -m 644 system/imx678-mipi.conf /etc/modprobe.d/imx678-mipi.conf
echo 4 > /sys/module/imx678_mipi/parameters/lanes 2>/dev/null || true
install -m 644 system/90-minicam-led.rules /etc/udev/rules.d/90-minicam-led.rules
install -m 644 system/99-cedar-venc.rules /etc/udev/rules.d/99-cedar-venc.rules
udevadm control --reload
udevadm trigger --action=add --subsystem-match=leds
udevadm trigger --action=add --subsystem-match=dma_heap
udevadm trigger --action=add --name-match=cedar_dev --name-match=cedar_dev_ve2 || true
systemctl daemon-reload
systemctl enable minicam-api.service
# solver started on demand by its socket; a running one is restarted on its new binary
if [ -x /opt/minicam/native/platesolve/minicam-platesolve ]; then
	systemctl enable --now minicam-platesolve.socket
	systemctl try-restart minicam-platesolve.service
fi
systemctl restart minicam-api.service
systemctl try-restart minicam-guider.service
