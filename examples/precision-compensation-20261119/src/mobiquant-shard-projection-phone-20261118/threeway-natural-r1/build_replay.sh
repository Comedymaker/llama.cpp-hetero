#!/bin/sh
set -eu
cc=/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++
"$cc" --target=aarch64-none-linux-android34 -march=armv8.2-a+fp16 -std=c++17 -O3 -DNDEBUG -pthread \
  -I/queue/include -I/queue/src -I/queue/ggml/include -I/src/contiguous-block-pipeline-20261109/integration \
  -I/src/dynamic-channel-resident-20261109/integration/frontend -I/queue/examples/layerskip -I/gate /new/frontend/frontend.cpp \
  -L/third/build-android -L/work '-Wl,-rpath,$ORIGIN' -Wl,--export-dynamic -Wl,--allow-shlib-undefined \
  -lllama -lggml -lggml-base -lggml-cpu -ldl -lm -o /out/llama-zx-fresh
