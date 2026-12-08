#!/usr/bin/env bash
# Run manually on the server, inside the intended evaluation environment.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPAIR_PYTHON="${MIGRATION_REPAIR_PYTHON:-python}"
exec "$REPAIR_PYTHON" "$SCRIPT_DIR/repair_migrated_packages.py" "$@"
