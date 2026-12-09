#!/bin/sh
# Builds ZONOS3-Mini's C++/ggml server for a Mac (Apple Silicon, Metal): the same source and
# commit as the Docker image (see Dockerfile), installed into $VOICE_ENVS/zonos3, where
# start.sh points ZONOS3_SERVER. Needs Xcode (for the Metal compiler) and git; cmake comes
# from uvx. About two minutes.
set -eu
VOICE_ENVS="${VOICE_ENVS:-$HOME/.voice-envs}"
SRC="$VOICE_ENVS/zonos3-src"
OUT="$VOICE_ENVS/zonos3"
COMMIT=b820f6da278862d7c2db3e628d21cbae85983720
PATCH="$(cd "$(dirname "$0")" && pwd)/zonos3-min-frames.patch"

[ -d "$SRC/.git" ] || git clone https://github.com/Zyphra/ZONOS3-Mini.git "$SRC"
cd "$SRC"
git fetch -q origin "$COMMIT" 2>/dev/null || true
git checkout -q -f "$COMMIT"
# Lets a request set min_frames, which the worker uses to retake a reading that was cut off.
git apply "$PATCH"
git submodule update --init servers/ggml/ggml
cd servers/ggml
# The Metal shaders are embedded in the binary, so it needs no files beside it at run time.
uvx --from cmake cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_BUILD_TYPE=Release
uvx --from cmake cmake --build build -j "$(sysctl -n hw.ncpu)" --target zonos3-server
mkdir -p "$OUT"
cp build/zonos3-server "$OUT/"
cp "$SRC/LICENSE" "$OUT/"
echo "Built $OUT/zonos3-server"
