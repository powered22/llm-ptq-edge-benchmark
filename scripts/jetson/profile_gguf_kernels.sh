#!/usr/bin/env bash
# Count CUDA kernels per decoded token for the GGUF formats (llama-bench) with Nsight Systems.
# Each format is profiled at -n 32 and -n 64 (no prompt); (k64 - k32) / 32 cancels warmup and setup.
# CUDA graphs are traced per node so every kernel inside a graph is counted.
# Speeds measured under nsys are NOT valid; use only the kernel counts.
#
# Usage (repo root): bash scripts/jetson/profile_gguf_kernels.sh [model_tag]
#   model_tag default: qwen2.5_0.5b_instruct  (GGUF dir results/<tag>_gguf/)
set -euo pipefail

TAG="${1:-qwen2.5_0.5b_instruct}"
GGUF_DIR="results/${TAG}_gguf"
OUT="results/nsys/${TAG}"
BENCH="external/llama.cpp/build/bin/llama-bench"
SCHEMES=(F16 Q8_0 Q4_K_M Q4_0)
mkdir -p "$OUT"

count() {  # prints "<kernel instances> <total kernel ns>"
  nsys stats --report cuda_gpu_kern_sum --format csv "$1" 2>/dev/null |
    awk -F, 'NR>1 && $3 ~ /^[0-9]+$/ {n += $3; t += $2} END {printf "%d %d\n", n, t}'
}

for s in "${SCHEMES[@]}"; do
  f="$GGUF_DIR/${TAG}-${s}.gguf"
  [[ -f "$f" ]] || { echo "[skip] $f not found"; continue; }
  for n in 32 64; do
    echo "[profile] $s n=$n"
    sync; sudo -n sh -c "echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null || true
    nsys profile --trace=cuda --cuda-graph-trace=node --force-overwrite true \
      -o "$OUT/${s}_n${n}" "$BENCH" -m "$f" -p 0 -n "$n" -r 1 -ngl 99 > "$OUT/${s}_n${n}.log" 2>&1 \
      || echo "[fail] $s n=$n, see $OUT/${s}_n${n}.log"
    if grep -q "failed to load model" "$OUT/${s}_n${n}.log"; then
      echo "[fail] $s n=$n could not load the model (memory?)"; rm -f "$OUT/${s}_n${n}.nsys-rep"
    fi
  done
done

echo ""
echo "scheme,kernels_n64,kernels_n32,kernels_per_token,gpu_kernel_ms_per_token" | tee "$OUT/kernels.csv"
for s in "${SCHEMES[@]}"; do
  [[ -f "$OUT/${s}_n64.nsys-rep" && -f "$OUT/${s}_n32.nsys-rep" ]] || continue
  read -r a ta < <(count "$OUT/${s}_n64.nsys-rep")
  read -r b tb < <(count "$OUT/${s}_n32.nsys-rep")
  awk -v s="$s" -v a="$a" -v b="$b" -v ta="$ta" -v tb="$tb" \
    'BEGIN {printf "%s,%d,%d,%.1f,%.2f\n", s, a, b, (a-b)/32, (ta-tb)/32/1e6}' | tee -a "$OUT/kernels.csv"
done
