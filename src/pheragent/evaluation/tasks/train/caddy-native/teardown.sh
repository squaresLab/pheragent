#!/bin/sh
set -eu
pkill -x "caddy" >/dev/null 2>&1 || true
