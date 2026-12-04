#!/usr/bin/env bash
# Build the HF Space bundle in dist/space (code only). Set keys and login as Space secrets.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist/space && mkdir -p dist/space
cp app.py dist/space/
cp -r class_quality dist/space/class_quality
find dist/space -name "__pycache__" -prune -exec rm -rf {} +
cp deploy/space_README.md dist/space/README.md
cp deploy/requirements.txt deploy/packages.txt dist/space/
echo "Space bundle ready in dist/space:"; (cd dist/space && find . -type f | sort)
