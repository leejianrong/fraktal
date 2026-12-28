#!/usr/bin/env bash
# Build the two images of the hosted demo. Run from the repo root.
#   deploy/build.sh export   write deploy/site (the Godot web export of the demo tile)
#   deploy/build.sh images   podman (or docker) build fraktal-sim and fraktal-web
# Nothing is pushed anywhere. Tag and push the images, or load them into k3s, yourself.
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE="${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}"
case "${1:-}" in
  export)
    W="$(mktemp -d)"
    # the same world as deploy/Dockerfile.sim, so the packed tile matches the simulated one
    uv run fraktal generate --fallback procedural --center 104.0 1.5 --biome manila_quezon \
      --size-m 1200 --seed 3 --out "$W/world"
    uv run fraktal scene "$W/world" --out "$W/scene" --size-m 400
    rm -rf deploy/site
    python3 scripts/godot/export_web.py "$W/scene" deploy/site
    rm -rf "$W"
    ;;
  images)
    [ -f deploy/site/index.html ] || { echo "run 'deploy/build.sh export' first" >&2; exit 1; }
    "$ENGINE" build -f deploy/Dockerfile.sim -t "${SIM_IMAGE:-fraktal-sim:dev}" .
    "$ENGINE" build -f deploy/Dockerfile.web -t "${WEB_IMAGE:-fraktal-web:dev}" .
    ;;
  *) echo "usage: $0 export|images" >&2; exit 2 ;;
esac
