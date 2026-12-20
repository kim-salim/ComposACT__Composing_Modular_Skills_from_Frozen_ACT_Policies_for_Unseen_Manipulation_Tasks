#!/usr/bin/env bash
set -euo pipefail

gui_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
port="${1:-8765}"

cd "${gui_root}"
echo "A0509 Semantic Dijkstra Lab (static visualization only)"
echo "URL: http://127.0.0.1:${port}"
echo "Robot/ROS connection: disabled"
exec python3 -m http.server "${port}" --bind 127.0.0.1
