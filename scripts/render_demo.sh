#!/usr/bin/env bash
# Render the 8 presentation stills (1080p, fixed camera) into output/demo/.
#
# Each step adds back one feature on top of the previous, mirroring the
# build-up narrative described in the README. Step 9 (cinematic animation)
# is rendered separately because it produces 1508 frames.
#
# Run it as scripts/render_demo.sh. Re-runs are idempotent: they overwrite
# output/demo/step_*.png. Build the binary first; if you have a CUDA build,
# point BIN below at that one instead.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${ROOT}/build/bin/singularity"
RES="1080p"
# snapshot writes to output/snapshot and --out is just the basename, so we
# rename the results into output/demo at the end.
OUT_REL="../demo"
OUT_DIR="${ROOT}/output/demo"

if [[ ! -x "${BIN}" ]]; then
    echo "Build the renderer first: make    (or make USE_CUDA=1)" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

# Each entry: name | flags-disabling-features-not-yet-introduced
#
# Defaults are full quality, so we strip features back to step 1 and
# re-introduce them one at a time.
declare -a STEPS=(
  "step_1_skybox_only|--no-curvature --no-disk --no-noise --no-doppler --no-scattering --no-photon-ring --no-aa --no-post"
  "step_2_lensing|--no-disk --no-noise --no-doppler --no-scattering --no-photon-ring --no-aa --no-post"
  "step_3_smooth_disk|--no-noise --no-doppler --no-scattering --no-photon-ring --no-aa --no-post"
  "step_4_noise_and_scattering|--no-doppler --no-photon-ring --no-aa --no-post"
  "step_5_doppler|--no-photon-ring --no-aa --no-post"
  "step_6_photon_ring|--no-aa --no-post"
  "step_7_aa|--no-post"
  "step_8_post|"
)

for entry in "${STEPS[@]}"; do
    name="${entry%%|*}"
    rest="${entry#*|}"
    echo
    echo "=== ${name} ==="
    # shellcheck disable=SC2086
    "${BIN}" snapshot "${RES}" ${rest} --out "${name}"
    # snapshot writes to output/snapshot/<name>.{png,exr}; move to output/demo/.
    mv -f "${ROOT}/output/snapshot/${name}.png" "${OUT_DIR}/${name}.png"
    if [[ -f "${ROOT}/output/snapshot/${name}.exr" ]]; then
        mv -f "${ROOT}/output/snapshot/${name}.exr" "${OUT_DIR}/${name}.exr"
    fi
done

echo
echo "All stills written to ${OUT_DIR}/"
echo
echo "Step 9 (cinematic animation) is a 1508-frame render. To produce it:"
echo "  ${BIN} cinematic"
echo "  ffmpeg -framerate 24 -i output/cinematic/frame_%04d.png \\"
echo "         -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p \\"
echo "         -vf scale=1920:1080 output/cinematic.mp4"
