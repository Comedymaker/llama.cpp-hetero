#!/bin/sh
set -eu
cd /work/backend/build-dsp
cmd=$(ninja -t commands | grep ' -c /work/backend/htp/matmul-ops.c' | head -1 | sed \
 -e 's@/work/backend/htp/matmul-ops.c@/new/backend/htp/matmul-ops.c@g' \
 -e 's@-MF CMakeFiles/ggml-htp-v79.dir/matmul-ops.c.obj.d@-MF /out/arq2r.d@g' \
 -e 's@ -o CMakeFiles.* -c @ -DGATE35_ENABLE=1 -DGATE35_NATIVE=1 -DGATE35_PACKED=1 -DGATE35_VECTOR_SIGNS=1 -DGATE35_VECTOR_CHECK=1 -DGATE35_VECTOR_MASK=1 -DGATE35_FAST_PREP=1 -DGATE35_R11_PREP=0 -DGATE35_ASYNC_PREP=1 -DGATE35_STAGE0_DIRECT=1 -DGATE35_STAGE0_BITS=1 -o /out/arq2r.o -c @')
test -n "$cmd"
case "${ARQ2R_RETURN_TEST:-0}" in 0|1) ;; *) exit 2 ;; esac
sh -c "$cmd -DARQ2R_RETURN_TEST=${ARQ2R_RETURN_TEST:-0}"
ninja -t commands libggml-htp-v79.so | tail -1 | sed \
 -e 's@CMakeFiles/ggml-htp-v79.dir/matmul-ops.c.obj@/out/arq2r.o@g' \
 -e 's@-o libggml-htp-v79.so @-o /out/libggml-htp-v79-arq2r.so @' | sh


