#!/bin/sh
# Install the MULTICAM access point on the board (run as root from this folder).
set -e
cd "$(dirname "$0")"
install -m 600 multicam.conf /etc/hostapd/multicam.conf
install -m 644 90-multicam-ap.conf /etc/NetworkManager/conf.d/90-multicam-ap.conf
install -m 644 multicam-ap.service multicam-dhcp.service /etc/systemd/system/
systemctl daemon-reload
nmcli general reload conf || systemctl reload NetworkManager
systemctl enable multicam-ap.service multicam-dhcp.service
