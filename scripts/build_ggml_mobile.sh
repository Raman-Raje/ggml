#!/bin/bash

# Default values
BUILD_DIR_NAME="build-android"
GGML_ROOT="/local/mnt/workspace/ramashin/github/ggml"
DEFAULT_NDK_PATH="/local/mnt/workspace/ramashin/androidNDK/android-ndk-r27c"

# Input parameters
BUILD_DIR="${1:-$BUILD_DIR_NAME}"
NDK_PATH="${2:-$DEFAULT_NDK_PATH}"

# Full path to build directory
FULL_BUILD_DIR="$GGML_ROOT/$BUILD_DIR"

# Validate NDK path
if [ ! -d "$NDK_PATH" ]; then
  echo "Error: Provided NDK path does not exist: $NDK_PATH"
  exit 1
fi

echo "Using build directory: $FULL_BUILD_DIR"
echo "Using Android NDK path: $NDK_PATH"

# Clean and create build directory
rm -rf "$FULL_BUILD_DIR"
mkdir -p "$FULL_BUILD_DIR"
cd "$FULL_BUILD_DIR" || exit 1

# Run CMake
cmake \
  -DCMAKE_SYSTEM_NAME=Android \
  -DCMAKE_SYSTEM_VERSION=33 \
  -DCMAKE_ANDROID_ARCH_ABI=arm64-v8a \
  -DCMAKE_ANDROID_NDK="$NDK_PATH" \
  -DCMAKE_ANDROID_STL_TYPE=c++_shared \
  -DGGML_VULKAN=ON \
  -DGGML_OPENCL_USE_CLML=ON \
  -DGGML_OPENMP=OFF \
  "$GGML_ROOT"

# Build
make -j$(nproc)

echo "Build completed successfully."
