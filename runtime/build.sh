#!/bin/bash
# Build llama-completion with the DecNPU Hexagon backend for Android arm64 (host libraries + HTP v75 / v79 skels).
#
# Toolchain (set the variables, or use DOCKER=1 with the public snapdragon toolchain image, which has all three under /opt):
#   ANDROID_NDK          Android NDK r29
#   HEXAGON_SDK_ROOT     Hexagon SDK 6.6.0.0
#   HEXAGON_TOOLS_ROOT   Hexagon tools 19.0.07 (default: $HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07)
# Options (environment):
#   BUILD_DIR            build directory (default: <repo>/build-android)
#   SKIP_CHECKS=1        skip the static source checks run before the build
# Usage: runtime/build.sh [ninja targets...]
#   default targets: llama-completion ggml-hexagon ggml/src/ggml-hexagon/htp-v75 ggml/src/ggml-hexagon/htp-v79
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
SRC=$R/runtime/llama.cpp
HTP=$SRC/ggml/src/ggml-hexagon/htp
BUILD_DIR=${BUILD_DIR:-$R/build-android}
TARGETS="${*:-llama-completion ggml-hexagon ggml/src/ggml-hexagon/htp-v75 ggml/src/ggml-hexagon/htp-v79}"

if [ "$SKIP_CHECKS" != 1 ]; then
    T=$R/sched/tools
    python3 -I $T/dma_cache_lint.py $HTP                        || { echo "check failed: dma_cache_lint"; exit 1; }
    python3 -I $T/schedir/udma_registry.py                     || { echo "check failed: udma_registry"; exit 1; }
    python3 -I $T/schedir/fence_lint.py $HTP                   || { echo "check failed: fence_lint"; exit 1; }
    python3 -I $T/schedir/static_read_lint.py $HTP > /dev/null || { echo "check failed: static_read_lint"; exit 1; }
    python3 -I $T/schedir/vtcm_carve_lint.py $HTP > /dev/null  || { echo "check failed: vtcm_carve_lint"; exit 1; }
    python3 -I $T/schedir/carve_check.py $HTP > /dev/null      || { echo "check failed: carve_check"; exit 1; }
fi

F="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto -D_GNU_SOURCE"

configure_and_build() {   # $1 = source dir, $2 = build dir, $3 = NDK, $4 = SDK, $5 = tools
    mkdir -p "$2"
    if [ ! -f "$2/build.ninja" ]; then
        cmake -S "$1" -B "$2" -G Ninja \
            -DCMAKE_TOOLCHAIN_FILE="$3/build/cmake/android.toolchain.cmake" \
            -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
            -DGGML_HEXAGON=ON -DGGML_OPENCL=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
            -DHEXAGON_SDK_ROOT="$4" -DHEXAGON_TOOLS_ROOT="$5" \
            -DPREBUILT_LIB_DIR=android_aarch64 -DCMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/..' \
            -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F"
    fi
    ninja -C "$2" $TARGETS
}

if [ "$DOCKER" = 1 ]; then
    mkdir -p "$BUILD_DIR"
    docker run --rm -u "$(id -u):$(id -g)" --platform linux/amd64 -v "$R:/repo" -v "$BUILD_DIR:/build" \
        -e TARGETS="$TARGETS" -e F="$F" ghcr.io/snapdragon-toolchain/arm64-android:v0.7 bash -c "$(declare -f configure_and_build); \
        configure_and_build /repo/runtime/llama.cpp /build /opt/android-ndk-r29 /opt/hexagon/6.6.0.0 /opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/19.0.07"
else
    : "${ANDROID_NDK:?set ANDROID_NDK (Android NDK r29) or use DOCKER=1}"
    : "${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT (Hexagon SDK 6.6.0.0) or use DOCKER=1}"
    HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07}
    configure_and_build "$SRC" "$BUILD_DIR" "$ANDROID_NDK" "$HEXAGON_SDK_ROOT" "$HEXAGON_TOOLS_ROOT"
fi

echo "build OK -> $BUILD_DIR"
echo "  host:  $BUILD_DIR/bin/llama-completion, $BUILD_DIR/bin/lib*.so"
echo "  skels: $BUILD_DIR/ggml/src/ggml-hexagon/libggml-htp-v75.so, libggml-htp-v79.so"
