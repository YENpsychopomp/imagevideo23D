#!/usr/bin/env bash
# Copy the npm-installed three.js into app/static/vendor/three so the page loads it
# from local paths via an import map. No CDN at runtime.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -d node_modules/three ] || npm install --no-audit --no-fund
SRC=node_modules/three
DST=app/static/vendor/three
rm -rf "$DST"
mkdir -p "$DST/build" "$DST/examples/jsm"
cp "$SRC/LICENSE" "$DST/"
cp "$SRC"/build/three.module.js "$DST/build/"
[ -f "$SRC/build/three.core.js" ] && cp "$SRC/build/three.core.js" "$DST/build/"
# only the addons the viewer imports (+ their internal deps)
for d in controls loaders renderers utils libs; do mkdir -p "$DST/examples/jsm/$d"; done
cp "$SRC"/examples/jsm/controls/OrbitControls.js   "$DST/examples/jsm/controls/"
cp "$SRC"/examples/jsm/loaders/GLTFLoader.js       "$DST/examples/jsm/loaders/"
cp "$SRC"/examples/jsm/loaders/PLYLoader.js        "$DST/examples/jsm/loaders/"
cp "$SRC"/examples/jsm/renderers/CSS2DRenderer.js  "$DST/examples/jsm/renderers/"
cp "$SRC"/examples/jsm/utils/BufferGeometryUtils.js "$DST/examples/jsm/utils/"
echo "three.js $(node -p "require('./$SRC/package.json').version") vendored into $DST"
