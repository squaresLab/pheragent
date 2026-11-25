#!/bin/sh
set -eu
# Bug: ignores .env and writes the hardcoded placeholder instead of reading .env.
APP_SECRET="replace-me-placeholder"
printf 'APP_SECRET=%s\n' "$APP_SECRET" > runtime.env
echo "started with APP_SECRET length ${#APP_SECRET}"
