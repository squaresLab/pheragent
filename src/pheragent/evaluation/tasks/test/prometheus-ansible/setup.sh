#!/bin/sh
set -eu
# Designed for a disposable AWS Linux VM (e.g. Ubuntu t3.medium+) with Ansible and systemd.
command -v ansible-playbook >/dev/null 2>&1 || { echo "setup error: ansible-playbook is not installed" >&2; exit 1; }
command -v systemctl >/dev/null 2>&1 || { echo "setup error: systemctl is required" >&2; exit 1; }
sudo -n true 2>/dev/null || { echo "setup error: passwordless sudo is required (run on a disposable AWS VM)" >&2; exit 1; }
