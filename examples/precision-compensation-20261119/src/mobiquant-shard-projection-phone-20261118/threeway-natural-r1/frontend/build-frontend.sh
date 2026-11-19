#!/bin/sh
set -eu
# Mount this directory at /new and the existing source trees read-only at /queue,
# /pipeline, /integration and /dynamic. Mount a fresh writable output at /out.
/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++ \
  --target=aarch64-none-linux-android34 -march=armv8.2-a+fp16 -std=c++17 -O3 -DNDEBUG -pthread \
  -I/queue/include -I/queue/src -I/queue/ggml/include -I/integration -I/dynamic/frontend \
  -I/queue/examples/layerskip -I/pipeline /new/frontend.cpp \
  -L/pipeline/runtime/host -L/pipeline/runtime '-Wl,-rpath,$ORIGIN' \
  -Wl,--export-dynamic -Wl,--allow-shlib-undefined -lllama -lggml -lggml-base -lggml-cpu -ldl -lm \
  -o /out/llama-allq2-full2-r19
