#!/bin/bash
# Source this only after runtime extraction; shared inputs remain unchanged.
set -euo pipefail
SRER_STAGE_ROOT=${1:?job local directory required}
SRER_IMAGE_SOURCE=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/data/normlens_images
SRER_IMAGE_KB=$(du -skL "$SRER_IMAGE_SOURCE" | awk '{print $1}')
SRER_FREE_KB=$(df -Pk "$SRER_STAGE_ROOT" | awk 'END {print $4}')
echo "stage_images_kb=$SRER_IMAGE_KB local_free_kb=$SRER_FREE_KB"
if (( SRER_FREE_KB < SRER_IMAGE_KB + 2097152 )); then
  echo 'Insufficient node-local image/cache staging space' >&2; exit 2
fi
mkdir -p "$SRER_STAGE_ROOT/recovered" "$SRER_STAGE_ROOT/normlens_images"
timeout 600 tar -xzf srer_expansion_20261123/audit/srer_source_and_cache.tar.gz -C "$SRER_STAGE_ROOT/recovered"
# Follow image symlinks while streaming so every subsequent image read is local.
timeout 900 tar -chf - -C "$SRER_IMAGE_SOURCE" . | timeout 900 tar -xf - -C "$SRER_STAGE_ROOT/normlens_images"
