#!/bin/sh
set -eu
CXX=/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++
ROOT=/src
OLD=$ROOT/dynamic-channel-resident-20261109
NEW=$ROOT/contiguous-block-pipeline-20261109
MIX=$ROOT/mixed-q23-phone573-20261024
C='--target=aarch64-none-linux-android34 -march=armv8.2-a+fp16 -std=c++17 -O3 -pthread'
I="-I/queue/include -I/queue/src -I/queue/ggml/include -I$OLD/integration/frontend -I/queue/examples/layerskip"
"$CXX" $C -DNDEBUG $I "$NEW/integration/frontend.cpp" -L"$OLD/resident-runtime" -L"$MIX" -Wl,-rpath,'$ORIGIN' -Wl,--export-dynamic -Wl,--allow-shlib-undefined -lllama -lggml-hexagon -lggml -lggml-base -lggml-cpu -ldl -lm -o /out/llama-column-hvx
sha256sum /out/llama-column-hvx
