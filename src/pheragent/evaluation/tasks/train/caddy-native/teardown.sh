#!/bin/sh
set -eu
pkill -f "caddy" >/dev/null 2>&1 || true
