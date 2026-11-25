#!/bin/sh
set -eu
if ! sudo -n true 2>/dev/null; then
  exit 0
fi
for svc in prometheus node_exporter; do
  if systemctl list-unit-files "${svc}.service" >/dev/null 2>&1; then
    sudo -n systemctl stop "$svc" >/dev/null 2>&1 || true
    sudo -n systemctl disable "$svc" >/dev/null 2>&1 || true
  fi
done
sudo -n rm -rf /etc/prometheus /var/lib/prometheus /etc/systemd/system/prometheus.service /etc/systemd/system/node_exporter.service /usr/local/bin/prometheus /usr/local/bin/promtool /usr/local/bin/node_exporter
sudo -n systemctl daemon-reload >/dev/null 2>&1 || true
