#!/bin/sh
set -eu
cat > service.state <<'EOF'
STATUS=running
VERSION=1.0
EOF
echo "clean-service installed"
