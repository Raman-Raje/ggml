#!/bin/bash

# Usage: ./script.sh <DEVICE_ID> <REMOTE_DIR> <BINARY_NAME>
# Example: ./script.sh 39e86761 /data/local/tmp/ramashin/ggml test-tether

DEVICE_ID=$1
REMOTE_DIR=$2
BINARY_NAME=$3

# Build directories
BUILD_DIR="/local/mnt/workspace/ramashin/github/ggml/build-android"
BUILD_BIN_DIR="${BUILD_DIR}/bin"
BUILD_LIB_DIR="${BUILD_DIR}/src"
BUILD_VULKAN_LIB="${BUILD_LIB_DIR}/ggml-vulkan/libggml-vulkan.so"

# libc++_shared
LIBCXX_SHARED="/local/mnt/workspace/ramashin/androidNDK/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"

# Remote directories
BIN_DIR="$REMOTE_DIR/bin"
LIB_DIR="$REMOTE_DIR/lib"
OUTPUT_FILE="${BINARY_NAME}.log"

# Validate inputs
if [[ -z "$DEVICE_ID" || -z "$REMOTE_DIR" || -z "$BINARY_NAME" ]]; then
  echo "Usage: $0 <DEVICE_ID> <REMOTE_DIR> <BINARY_NAME>"
  exit 1
fi

# Check required files
if [[ ! -f "$BUILD_BIN_DIR/$BINARY_NAME" ]]; then
  echo "Error: Binary not found: $BUILD_BIN_DIR/$BINARY_NAME"
  exit 1
fi

if [[ ! -f "$BUILD_VULKAN_LIB" ]]; then
  echo "Error: Vulkan library not found: $BUILD_VULKAN_LIB"
  echo "Make sure you built the OpenCL backend (with -DGGML_OPENCL=ON)"
  exit 1
fi

LIB_FILES=("$BUILD_LIB_DIR"/libggml*.so)
if [[ ${#LIB_FILES[@]} -eq 0 || ! -f "${LIB_FILES[0]}" ]]; then
  echo "Error: No libggml*.so files found in $BUILD_LIB_DIR"
  exit 1
fi

# Step 1: Create directories on the device
adb -s "$DEVICE_ID" shell "mkdir -p $BIN_DIR $LIB_DIR"

# Step 2: Push libc++_shared 
adb -s "$DEVICE_ID" push "$LIBCXX_SHARED" "$LIB_DIR"

# Step 3: Push binaries and libraries
adb -s "$DEVICE_ID" push "$BUILD_BIN_DIR/$BINARY_NAME" "$BIN_DIR"
adb -s "$DEVICE_ID" push "${LIB_FILES[@]}" "$LIB_DIR"
adb -s "$DEVICE_ID" push "$BUILD_VULKAN_LIB" "$LIB_DIR"

# Step 4: Run the binary on the device and redirect output to a file
adb -s "$DEVICE_ID" shell <<EOF
export LD_LIBRARY_PATH=$LIB_DIR:\$LD_LIBRARY_PATH
cd $BIN_DIR
chmod +x $BINARY_NAME
./$BINARY_NAME > $REMOTE_DIR/$OUTPUT_FILE 2>&1
EOF

# Step 5: Pull the output file back to the host
adb -s "$DEVICE_ID" pull "$REMOTE_DIR/$OUTPUT_FILE" .
echo "Output file pulled to: $PWD/$OUTPUT_FILE"
