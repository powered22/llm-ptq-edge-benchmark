#!/usr/bin/env bash
# Same-session comparison on the Jetson: AutoAWQ fused-kernel run first, then two controls
# (HF FP16 and GGUF Q4_0 of the same model), all under the paper protocol
# (run after a fresh headless console boot, as in run_scaling_console.sh; 256 prompt + 64 greedy tokens, 5 timed reps after warm-up,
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
#   AWQ_NO_FUSE (default 1) skip AutoAWQ fused attention (needs flash-attn, not installed); 4-bit GEMM kernels still used
#   TAG         label prefix (default qwen2.5-0.5b-instruct)
#
# Labels written (rows appended to results/jetson_hf/summary.csv and results/jetson_gguf/summary.csv):
#   <TAG>_autoawqW4A16_gemm, <TAG>_fp16_ctrl_awqenv (FP16 in the autoawq env: same transformers as the AutoAWQ run),
#   <TAG>_fp16_ctrl (FP16 in the ptq-benchmark env, as in the paper), <TAG>_Q4_0_ctrl
set -euo pipefail

AWQ_CKPT="${1:?usage: $0 <autoawq-checkpoint-dir> <awq-env-bin-dir>}"
AWQ_BIN="${2:?usage: $0 <autoawq-checkpoint-dir> <awq-env-bin-dir>}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

TAG="${TAG:-qwen2.5-0.5b-instruct}"
FP16_PATH="${FP16_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
GGUF_Q4_0="${GGUF_Q4_0:-$REPO_ROOT/results/qwen2.5_0.5b_instruct_gguf/qwen2.5_0.5b_instruct-Q4_0.gguf}"

# ---- same preflight and per-run memory prep as scripts/jetson/run_scaling_console.sh ----
if [[ "${ALLOW_DESKTOP:-0}" != "1" ]] && pgrep -x "gnome-shell|Xorg|gdm-wayland-session|gdm-x-session" >/dev/null 2>&1; then
    echo "ERROR: the desktop is running. Boot to the text console first (sudo systemctl set-default multi-user.target && sudo reboot)."
    exit 1
fi
sudo -n true 2>/dev/null || { echo "ERROR: run 'sudo -v' first, then start this script again."; exit 1; }

prep_mem() {
    sudo swapoff -a && sudo swapon -a
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    echo 1 | sudo tee /proc/sys/vm/compact_memory >/dev/null 2>&1 || true
    sleep 3
    free -m | sed -n 1,3p
}

[[ -d "$AWQ_CKPT" ]] || { echo "ERROR: $AWQ_CKPT not found"; exit 1; }
[[ -x "$AWQ_BIN/python3" ]] || { echo "ERROR: $AWQ_BIN/python3 not found"; exit 1; }
[[ -f "$GGUF_Q4_0" ]] || { echo "ERROR: $GGUF_Q4_0 not found"; exit 1; }

echo "=== 1/4 AutoAWQ GEMM kernels (layers not fused) ==="
prep_mem
AWQ_NO_FUSE="${AWQ_NO_FUSE:-1}" PATH="$AWQ_BIN:$PATH" "$REPO_ROOT/scripts/jetson/benchmark_hf_jetson.sh" "$AWQ_CKPT" awq "${TAG}_autoawqW4A16_gemm"

echo "=== 2/4 control: HF FP16, same autoawq environment (same transformers version as the AutoAWQ run) ==="
prep_mem
PATH="$AWQ_BIN:$PATH" "$REPO_ROOT/scripts/jetson/benchmark_hf_jetson.sh" "$FP16_PATH" fp16 "${TAG}_fp16_ctrl_awqenv"

echo "=== 3/4 control: HF FP16, ptq-benchmark environment (as in the paper) ==="
prep_mem
"$REPO_ROOT/scripts/jetson/benchmark_hf_jetson.sh" "$FP16_PATH" fp16 "${TAG}_fp16_ctrl"

echo "=== 4/4 control: GGUF Q4_0 ==="
prep_mem
"$REPO_ROOT/scripts/jetson/benchmark_gguf_jetson.sh" "$GGUF_Q4_0" "${TAG}_Q4_0_ctrl"

echo "Done. Compare the three new rows (and the paper values 12.0 and 89.8 tok/s for 0.5B) in:"
echo "  results/jetson_hf/summary.csv   results/jetson_gguf/summary.csv"
