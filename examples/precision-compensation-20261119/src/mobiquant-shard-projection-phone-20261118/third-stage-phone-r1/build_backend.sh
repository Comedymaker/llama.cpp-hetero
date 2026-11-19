#!/bin/sh
set -eu
cd /queue/build-android
obj=ggml/src/ggml-hexagon/CMakeFiles/ggml-hexagon.dir/ggml-hexagon.cpp.o
cmd=$(ninja -t commands "$obj" | tail -n1 | sed -e 's|/queue/ggml/src/ggml-hexagon/ggml-hexagon.cpp|/new/backend/ggml-hexagon.cpp|g' -e "s|$obj|/out/hexagon.o|g")
sh -c "$cmd -MF /out/hexagon.d -I/new/backend -I/old/backend -I/work/backend -I/queue/ggml/src/ggml-hexagon"
cmd=$(ninja -t commands bin/libggml-hexagon.so | tail -n1 | sed -e "s|$obj|/out/hexagon.o|g" -e 's|-o bin/libggml-hexagon.so |-o /out/libggml-hexagon.so |g' -e 's|dependency-file=ggml/src/ggml-hexagon/CMakeFiles/ggml-hexagon.dir/link.d|dependency-file=/out/hexagon-link.d|g' -e 's|bin/libggml-base.so|/work/libggml-base.so|g')
sh -c "$cmd"
