#!/bin/sh
set -eu
/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++ \
 --target=aarch64-none-linux-android34 -march=armv8.2-a+fp16 -std=c++17 -O3 -DNDEBUG -pthread \
 -I/queue/include -I/queue/src -I/queue/ggml/include -I/src/contiguous-block-pipeline-20261109/integration \
 -I/src/dynamic-channel-resident-20261109/integration/frontend -I/queue/examples/layerskip -I/gate \
 /new/direct-frontend/frontend.cpp -L/direct/host -L/direct '-Wl,-rpath,$ORIGIN' \
 -Wl,--export-dynamic -Wl,--allow-shlib-undefined -lllama -lggml -lggml-base -lggml-cpu -ldl -lm \
 -o /out/llama-zx-bits
