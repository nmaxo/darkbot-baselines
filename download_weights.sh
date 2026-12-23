#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="https://github.com/nmaxo/darkbot-baselines/releases/download/v0.1"

mkdir -p "$ROOT/idp3_server/weights" \
         "$ROOT/graspgenx_server/weights/release/gen" \
         "$ROOT/graspgenx_server/weights/release/dis"

download() {
  local url="$1" dst="$2"
  if [ -f "$dst" ]; then
    echo "Already exists: $dst"
    return
  fi
  echo "Downloading $(basename "$dst") ..."
  curl -fL --progress-bar "$url" -o "$dst.tmp"
  mv "$dst.tmp" "$dst"
}

download "$BASE_URL/idp3_latest.pt"            "$ROOT/idp3_server/weights/latest.pt"
download "$BASE_URL/graspgenx_gen_epoch736.pth" "$ROOT/graspgenx_server/weights/release/gen/epoch_736.pth"
download "$BASE_URL/graspgenx_dis_epoch1056.pth" "$ROOT/graspgenx_server/weights/release/dis/epoch_1056.pth"
echo "All weights downloaded."
