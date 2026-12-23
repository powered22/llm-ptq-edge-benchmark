#!/usr/bin/env bash
# Same-session comparison on the Jetson: AutoAWQ fused-kernel run first, then two controls
# (HF FP16 and GGUF Q4_0 of the same model), all under the paper protocol
# (run after a fresh headless console boot; 256 prompt + 64 greedy tokens, 5 timed reps after warm-up,
# throughput = 64 / end-to-end latency, tegrastats 200 ms, jetson_clocks).
#
# Usage (Qwen2.5-0.5B-Instruct example):
#   ./scripts/jetson/run_autoawq_vs_gguf_session.sh <autoawq-checkpoint-dir> <awq-env-bin-dir>
#
#   <awq-env-bin-dir>  bin folder of the SEPARATE python env that has autoawq installed, e.g.
#                      /home/shine/miniforge3/envs/autoawq/bin   (ptq-benchmark is left untouched)
#
# Optional env:
#   FP16_PATH   (default Qwen/Qwen2.5-0.5B-Instruct)
#   GGUF_Q4_0   (default ./results/qwen2.5_0.5b_instruct_gguf/qwen2.5_0.5b_instruct-Q4_0.gguf)
#   TAG         label prefix (default qwen2.5-0.5b-instruct)
#
# Labels written (rows appended to results/jetson_hf/summary.csv and results/jetson_gguf/summary.csv):
#   <TAG>_autoawqW4A16_fused, <TAG>_fp16_ctrl, <TAG>_Q4_0_ctrl
set -euo pipefail

AWQ_CKPT="${1:?usage: $0 <autoawq-checkpoint-dir> <awq-env-bin-dir>}"
AWQ_BIN="${2:?usage: $0 <autoawq-checkpoint-dir> <awq-env-bin-dir>}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

TAG="${TAG:-qwen2.5-0.5b-instruct}"
FP16_PATH="${FP16_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
GGUF_Q4_0="${GGUF_Q4_0:-$REPO_ROOT/results/qwen2.5_0.5b_instruct_gguf/qwen2.5_0.5b_instruct-Q4_0.gguf}"

[[ -d "$AWQ_CKPT" ]] || { echo "ERROR: $AWQ_CKPT not found"; exit 1; }
[[ -x "$AWQ_BIN/python3" ]] || { echo "ERROR: $AWQ_BIN/python3 not found"; exit 1; }
[[ -f "$GGUF_Q4_0" ]] || { echo "ERROR: $GGUF_Q4_0 not found"; exit 1; }

echo "=== 1/3 AutoAWQ fused kernels ==="
PATH="$AWQ_BIN:$PATH" "$REPO_ROOT/scripts/jetson/benchmark_hf_jetson.sh" "$AWQ_CKPT" awq "${TAG}_autoawqW4A16_fused"

echo "=== 2/3 control: HF FP16 ==="
"$REPO_ROOT/scripts/jetson/benchmark_hf_jetson.sh" "$FP16_PATH" fp16 "${TAG}_fp16_ctrl"

echo "=== 3/3 control: GGUF Q4_0 ==="
"$REPO_ROOT/scripts/jetson/benchmark_gguf_jetson.sh" "$GGUF_Q4_0" "${TAG}_Q4_0_ctrl"

echo "Done. Compare the three new rows (and the paper values 12.0 and 89.8 tok/s for 0.5B) in:"
echo "  results/jetson_hf/summary.csv   results/jetson_gguf/summary.csv"
