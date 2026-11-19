#!/system/bin/sh
set -eu
if [ "${ZX_FRESH_CLEAN:-}" != 1 ]; then
 exec env -i PATH=/system/bin:/system/xbin ZX_FRESH_CLEAN=1 /system/bin/sh "$0" "$@"
fi
Z=/data/local/tmp/Workspace/zx
X=$Z/autoround-v2-natural-threeway-20261119
D=$Z/autoround-v2-third-stage-phone-20261118
R=$D/runtime
OLD=$Z/mobiquant-shard-projection-phone-20261118/runtime-r1
DSP=$Z/autoround-v2-third-stage-hvx-20261119/vector-dsp
P=$D/pack-tail-r1
O=$Z/sevenb-nested-4g-20261111
B=$Z/llama-exp-humaneval-full-budgets-linear-20260929
mode=${1:-}
case "$mode" in two) levels=2; slot=0;; three) levels=3; slot=1;; *) exit 2;; esac
F=$X/$mode
G=$X/gates-$mode
test -f "$D/n128-ema-r1/complete"
if pidof llama-zx-fresh llama-zx-fixbit-r2 llama-zx-fixbit llama-zx-three llama-zx-load llama-cli >/dev/null; then
 echo PHONE_BUSY; exit 3
fi
mkdir "$F"
trap 'echo $? >"$F/exit"' EXIT
sha(){ sha256sum "$1" | awk '{print $1}'; }
(cd "$G" && sha256sum -c SHA256SUMS) >"$F/gate-hashes.log"
test "$(grep -c 'gatefp32: OK$' "$F/gate-hashes.log")" = 168
export LD_LIBRARY_PATH="$R:$OLD" ADSP_LIBRARY_PATH="$DSP" DSP_LIBRARY_PATH="$DSP" GGML_BACKEND_PATH="$R"
export GGML_HEXAGON_DEVICES=1 GGML_HEXAGON_MBUF=256 GGML_HEXAGON_VMEM=2048 GGML_HEXAGON_PROFILE=0
export ZX_NATURAL_RESIDUAL_LEVELS="$levels" ZX_GATE_BATCH4=1
export LLAMA_ARQ2R_LAYOUT_V3=1 LLAMA_ARQ2R_STAGE3="$slot" LLAMA_ARQ2R_PROJECTION_GATES=1 LLAMA_ARQ2R_SCHEDULE=prefetch
export LLAMA_ARQ2_DIR="$P/base" LLAMA_ARQ2R_DIR="$P/residual" LLAMA_ARQ2R_GATE_DIR="$G"
export LLAMA_ARQ2_VERIFIED_MANIFEST_SHA="$(sha "$P/base/manifest.json")" LLAMA_ARQ2R_VERIFIED_MANIFEST_SHA="$(sha "$P/residual/manifest.json")"
export LLAMA_TREE_LAZY_BUFFERS=1 LLAMA_BATCH_GAIN=cpu LLAMA_HTP_DIRECT_LOAD=1 LLAMA_HTP_RESIDENT_DIRECT=1 LLAMA_CPU_EARLY_ANON=1 LLAMA_QUANT_DIRECT=1
export LLAMA_Q4_PREPACK_DIR="$O/prepack4-r2" LLAMA_Q4_TENSOR_READERS=7 LLAMA_HTP_READ_ROUTE_TRACE=1 LLAMA_STI_SLOT_REUSE=1
export LLAMA_PIPELINE_TIMELINE=1 LLAMA_CLUSTER_TRACE=1 G35_TIMING=1 G35_COVERAGE_RESCUE=1 G35_WARM_BATCH_COST=0 G35_ALL_SINGLE=0
prompt=$B/prompts/human_eval_002.txt
sha256sum "$X/llama-zx-fresh" "$R/libllama.so" "$R/libggml-hexagon.so" "$DSP/libggml-htp-v79.so" "$prompt" "$P/base/manifest.json" "$P/residual/manifest.json" "$G/manifest.json" >"$F/provenance.sha256"
"$X/llama-zx-fresh" --batch-unit >"$F/unit.log" 2>&1
dumpsys battery | grep -E 'level:|temperature:' >"$F/battery-before.txt" || true
"$X/llama-zx-fresh" -m "$O/allshard-q4-reconstructed.gguf" -f "$prompt" \
  -n 128 -c 512 -b 64 -ub 64 -t 8 --exit-layer 8 --draft-max 10 --tail-device HTP0 --tail-offload-layers 25 \
  --tail-layer-stream --tail-stream-cache-layers 0 --tail-stream-cluster-layers 1 --tail-stream-slots 1 \
  --memory-budget-mib 3072 --runtime-reserve-mib 512 --ignore-eos --tree-gain-cost \
  --tree-max-nodes 63 --tree-top-k 4 --tree-verify-base-ms 478 --tree-node-ms .1 --tree-leaf-ms 1 \
  >"$F/output.txt" 2>"$F/run.log" &
child=$!
sh "$B/peak_monitor.sh" "$child" "$F/memory" run save-peak >"$F/monitor.log" 2>&1 & mon=$!
set +e
wait "$child"; rc=$?
wait "$mon"; mc=$?
set -e
test "$rc" = 0 && test "$mc" = 0 || { tail -n 50 "$F/run.log"; exit 4; }
grep -q 'layerskip generation 128 tokens' "$F/run.log"
grep -q '^ZXGATE3 phase=generation ' "$F/run.log"
if [ "$mode" = two ]; then ! grep '^ZXGATE3 ' "$F/run.log" | grep -E ' s3=[1-9]'; fi
awk 'NR>1 {n++; if($6>3145728) bad=1} END {exit(bad || !n)}' "$F/memory/samples.tsv"
dumpsys battery | grep -E 'level:|temperature:' >"$F/battery-after.txt" || true
touch "$F/complete"
echo COMPLETE_NATURAL "$mode"
