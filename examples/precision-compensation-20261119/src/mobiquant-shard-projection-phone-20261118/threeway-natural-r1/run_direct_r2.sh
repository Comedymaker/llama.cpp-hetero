#!/system/bin/sh
set -eu
if [ "${ZX_NATURAL_CLEAN:-}" != 1 ]; then
  exec env -i PATH=/system/bin:/system/xbin ZX_NATURAL_CLEAN=1 /system/bin/sh "$0" "$@"
fi
Z=/data/local/tmp/Workspace/zx
X=$Z/autoround-v2-natural-threeway-20261119
F=$X/direct-r2
O=$Z/sevenb-nested-4g-20261111
B=$Z/llama-exp-humaneval-full-budgets-linear-20260929
R=$Z/sevenb-shared-k-20261111/universal-r3/runtime
EXE=$X/llama-zx-bits
prompt=$B/prompts/human_eval_002.txt
if pidof llama-zx-fixbit-r2 llama-zx-fixbit llama-zx-pair llama-zx-three llama-shard-projection-db llama-split-stage llama-cli llama-arq2r >/dev/null; then
  echo PHONE_BUSY; exit 3
fi
mkdir -p "$X"
mkdir "$F"
trap 'rc=$?; echo "$rc" > "$F/exit"' EXIT
export LD_LIBRARY_PATH="$R" ADSP_LIBRARY_PATH="$R" DSP_LIBRARY_PATH="$R" GGML_BACKEND_PATH="$R"
export LD_PRELOAD="$R/libstaged-split.so"
export GGML_HEXAGON_DEVICES=1 GGML_HEXAGON_MBUF=256 GGML_HEXAGON_VMEM=2048 GGML_HEXAGON_PROFILE=0
export LLAMA_TREE_LAZY_BUFFERS=1 LLAMA_BATCH_GAIN=cpu LLAMA_HTP_DIRECT_LOAD=1 LLAMA_HTP_RESIDENT_DIRECT=1 LLAMA_CPU_EARLY_ANON=1 LLAMA_QUANT_DIRECT=1
export LLAMA_Q4_PREPACK_DIR="$O/prepack4-r2" LLAMA_Q4_TENSOR_READERS=7 LLAMA_HTP_READ_ROUTE_TRACE=1 LLAMA_STI_SLOT_REUSE=1
export LLAMA_PIPELINE_TIMELINE=1 LLAMA_CLUSTER_TRACE=1
export STAGED_SPLIT=1 STAGED_COPY_ON_READ=1 LLAMA_TAIL_QUEUE_READERS=1 LLAMA_NESTED_SMALLM_PIPE=1
export LLAMA_DUALPLANE_7B_BITS=2 LLAMA_DUALPLANE_BASE_DIR="$O/base2" LLAMA_MIX_COMPACT_DIR="$O/increment2"
sha256sum "$EXE" "$R/libstaged-split.so" "$R/libllama.so" "$R/libggml-hexagon.so" "$R/libggml-htp-v79.so" "$prompt" > "$F/provenance.sha256"
for manifest in "$O/base2/manifest.json" "$O/increment2/manifest.json" "$O/prepack4-r2/manifest.json"; do
  if [ -f "$manifest" ]; then sha256sum "$manifest" >> "$F/provenance.sha256"; fi
done
"$EXE" --batch-unit >"$F/unit.log" 2>&1
dumpsys battery | grep -E 'level:|temperature:' >"$F/battery-before.txt" || true
ps -A -o PID,TIME,STAT,NAME | grep llama-server >"$F/background-before.txt" || true
"$EXE" -m "$O/allshard-q4-reconstructed.gguf" -f "$prompt" -n 128 -c 512 -b 64 -ub 64 -t 8 \
  --exit-layer 8 --draft-max 10 --tail-device HTP0 --tail-offload-layers 25 --tail-layer-stream \
  --tail-stream-cache-layers 0 --tail-stream-cluster-layers 1 --tail-stream-slots 1 \
  --ignore-eos --tree-gain-cost --tree-max-nodes 63 --tree-top-k 4 \
  --tree-verify-base-ms 478 --tree-node-ms .1 --tree-leaf-ms 1 \
  --memory-budget-mib 3072 --runtime-reserve-mib 512 \
  --tail-stream-prefetch --tail-budget-prefetch --tail-budget-queue-layers 2 >"$F/output.txt" 2>"$F/run.log" &
child=$!
sh "$B/peak_monitor.sh" "$child" "$F/memory" run save-peak >"$F/monitor.log" 2>&1 & mon=$!
set +e
wait "$child"; rc=$?
wait "$mon"; mc=$?
set -e
ps -A -o PID,TIME,STAT,NAME | grep llama-server >"$F/background-after.txt" || true
dumpsys battery | grep -E 'level:|temperature:' >"$F/battery-after.txt" || true
test "$rc" = 0 && test "$mc" = 0 || { tail -n 80 "$F/run.log"; exit 1; }
grep -q 'layerskip generation 128 tokens' "$F/run.log"
awk 'NR>1 {n++; if($6>3145728) bad=1} END {exit(bad || !n)}' "$F/memory/samples.tsv" || { echo OWNED_PEAK_EXCEEDS_3GIB; exit 90; }
cat "$F/memory/summary.txt"
grep -E 'layerskip generation|n_drafted =|n_accept =|n_verify =|phase draft|phase tail' "$F/run.log" || true
touch "$F/complete"
echo COMPLETE_NATURAL_DIRECT
