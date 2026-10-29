#!/bin/sh
# Install or update Multicam on the board (run as root from this folder, after
# copying it to the board). Code in /opt/minicam, photos in /photos, timelapse
# sessions in /timelapse, state in
# /var/lib/minicam, service minicam-api (user radxa, port 8000).
set -e
cd "$(dirname "$0")"
install -d -o radxa -g radxa /opt/minicam /photos /timelapse /var/lib/minicam
cp -r opt/minicam/. /opt/minicam/
# Halide preview rendering (libhalide19-dev); without it the preview uses numpy.
if [ -d /usr/include/halide19 ]; then sh /opt/minicam/native/build.sh; fi
chown -R radxa:radxa /opt/minicam
install -m 644 etc/systemd/system/minicam-api.service /etc/systemd/system/
# Limited root rights for the service: poweroff, clock, sensor overlay and orientation (sudo), LED (udev).
install -m 755 system/minicam-settime /usr/local/sbin/minicam-settime
install -m 755 system/minicam-select-sensor /usr/local/sbin/minicam-select-sensor
install -m 755 system/minicam-sensor-flip /usr/local/sbin/minicam-sensor-flip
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
udevadm control --reload
udevadm trigger --action=add --subsystem-match=leds
systemctl daemon-reload
systemctl enable minicam-api.service
systemctl restart minicam-api.service
