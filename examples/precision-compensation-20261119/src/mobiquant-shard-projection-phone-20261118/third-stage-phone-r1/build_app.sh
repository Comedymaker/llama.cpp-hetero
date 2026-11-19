#!/bin/sh
set -eu
cd /queue/build-android
obj=src/CMakeFiles/llama.dir/llama-context.cpp.o
cmd=$(ninja -t commands "$obj" | tail -1 | sed -e 's|/queue/src/llama-context.cpp|/new/host/llama-context.cpp|g' -e "s|$obj|/out/context.o|g")
sh -c "$cmd -MF /out/context.d -I/new/host -I/old/host -I/work/host -I/queue/src -I/queue/ggml/src -DLLAMA_TREE_OLD_MODEL_OBJECTS"
cmd=$(ninja -t commands bin/libllama.so | tail -1 | sed -e 's|src/CMakeFiles/llama.dir/llama-context.cpp.o|/out/context.o|g' -e 's|src/CMakeFiles/llama.dir/llama-kv-cache.cpp.o|/prev/kv-lazy.o|g' -e 's|src/CMakeFiles/llama.dir/models/llama.cpp.o|/work/host/model-llama.o|g' -e 's|src/CMakeFiles/llama.dir/llama-model.cpp.o|src/CMakeFiles/llama.dir/llama-model-quant-direct.o|g' -e 's|src/CMakeFiles/llama.dir/llama-model-loader.cpp.o|src/CMakeFiles/llama.dir/llama-model-loader-quant-direct.o|g' -e 's|src/CMakeFiles/llama.dir/llama-mmap.cpp.o|src/CMakeFiles/llama.dir/llama-mmap-quant-direct.o|g' -e 's|-o bin/libllama.so |-o /out/libllama.so |g' -e 's|dependency-file=src/CMakeFiles/llama.dir/link.d|dependency-file=/out/llama-link.d|g')
sh -c "$cmd"
cc=/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++
"$cc" --target=aarch64-none-linux-android34 -march=armv8.2-a+fp16 -std=c++17 -O3 -DNDEBUG -pthread \
  -I/queue/include -I/queue/src -I/queue/ggml/include -I/src/contiguous-block-pipeline-20261109/integration \
  -I/src/dynamic-channel-resident-20261109/integration/frontend -I/queue/examples/layerskip -I/gate /new/frontend/frontend.cpp \
  -L/out -L/work '-Wl,-rpath,$ORIGIN' -Wl,--export-dynamic -Wl,--allow-shlib-undefined \
  -lllama -lggml -lggml-base -lggml-cpu -ldl -lm -o /out/llama-zx-three
"$cc" --target=aarch64-none-linux-android35 -O2 -std=c++17 /new/probe_third.cpp \
  -I/new -I/new/host -I/old/host -I/queue/ggml/include -I/queue/ggml/src/ggml-hexagon \
  -L/out -L/work -lggml-hexagon -lggml -lggml-base -llog -ldl -Wl,-rpath,'$ORIGIN' -o /out/probe-zx-three
echo COMPLETE_THIRD_APP
