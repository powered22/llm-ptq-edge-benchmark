"""Measure where the CPU-side time goes when an HF checkpoint decodes on the Jetson.

Purpose: the kernel profile (profile_hf_kernels.py) shows the same GPU work for FP16 and the
weight-only checkpoints (GPTQ W4A16, RTN W8A16), yet the quantized ones decode more slowly.
This script looks at the Python/CPU side instead. It reports

  1. wall-clock decode time per token (no profiler running), so FP16 and quantized runs can be compared;
  2. the Python functions with the most self time during decoding (cProfile);
  3. every function defined in compressed_tensors, with its call count, cumulative time and
     time per call. These are the extra wrappers that FP16 does not run.

cProfile slows Python down, so read the cProfile numbers as a ranking, not as exact times.
Use the wall-clock numbers (item 1) for the real per-token cost.

Usage on the Jetson (run once for the quantized checkpoint, once for FP16 as the reference):
    python3 scripts/jetson/profile_hf_cpu.py --model-path results/qwen2.5_0.5b_instruct_gptq_w4a16 --out results/cpu_gptq.txt
    python3 scripts/jetson/profile_hf_cpu.py --model-path Qwen/Qwen2.5-0.5B-Instruct --out results/cpu_fp16.txt
No sudo is needed.
"""
import argparse
import cProfile
import pstats
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

INPUT_LEN = 256  # same prompt length as benchmark_hf_jetson.py


def build_inputs(tokenizer):
    text = "The weather in the mountains is expected to change rapidly in the coming days. " * 80
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :INPUT_LEN].to("cuda")
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def generate(model, tokenizer, inputs, n_new):
    with torch.inference_mode():
        model.generate(**inputs, max_new_tokens=n_new, min_new_tokens=n_new,
                       do_sample=False, pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()


def timed(model, tokenizer, inputs, n_new, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        generate(model, tokenizer, inputs, n_new)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--new-tokens", type=int, default=32, help="tokens generated while profiling")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=None, help="also write the report to this file")
    args = ap.parse_args()

    lines = []
    log = lambda s="": (print(s), lines.append(s))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, device_map="cuda",
        low_cpu_mem_usage=True, trust_remote_code=True,
    ).eval()
    inputs = build_inputs(tokenizer)
    log(f"Model: {args.model_path}")
    log(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}")

    generate(model, tokenizer, inputs, 2)  # warm-up (decompression, cuBLAS init, caches)

    # 1. wall-clock decode time per token, without any profiler
    n = args.new_tokens
    t1 = timed(model, tokenizer, inputs, 1)
    tn = timed(model, tokenizer, inputs, n)
    per_token_ms = 1000 * (tn - t1) / (n - 1)
    log("\n== Wall-clock decode time (no profiler, best of 3) ==")
    log(f"  prefill + 1 token: {1000 * t1:.1f} ms")
    log(f"  prefill + {n} tokens: {1000 * tn:.1f} ms")
    log(f"  decode time per token: {per_token_ms:.2f} ms  ({1000 / per_token_ms:.2f} tok/s)")

    # 2. Python-level profile of the same run
    pr = cProfile.Profile()
    pr.enable()
    generate(model, tokenizer, inputs, n)
    pr.disable()
    stats = pstats.Stats(pr)
    rows = []
    for (fname, lineno, func), (cc, nc, tt, ct, _) in stats.stats.items():
        rows.append((fname, lineno, func, nc, tt, ct))

    log(f"\n== Top {args.top} Python functions by self time ({n} new tokens, cProfile) ==")
    log(f"  {'self ms':>9} {'calls':>8}  function")
    for fname, lineno, func, nc, tt, ct in sorted(rows, key=lambda r: -r[4])[: args.top]:
        short = fname.split("site-packages/")[-1]
        log(f"  {1000 * tt:9.1f} {nc:8d}  {short}:{lineno}({func})")

    # 3. functions defined in compressed_tensors (the wrapper code FP16 does not run)
    ct_rows = [r for r in rows if "compressed_tensors" in r[0]]
    log("\n== Functions defined in compressed_tensors (cumulative time) ==")
    if not ct_rows:
        log("  NONE: no compressed_tensors function ran during decoding.")
    else:
        log(f"  {'cum ms':>9} {'calls':>8} {'us/call':>9}  function")
        for fname, lineno, func, nc, tt, ct in sorted(ct_rows, key=lambda r: -r[5])[: args.top]:
            short = fname.split("site-packages/")[-1]
            log(f"  {1000 * ct:9.1f} {nc:8d} {1e6 * ct / max(nc, 1):9.1f}  {short}:{lineno}({func})")
        total_self = sum(r[4] for r in ct_rows)
        log(f"\n  total self time in compressed_tensors: {1000 * total_self:.1f} ms "
            f"over {n} tokens (cProfile-inflated)")

    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
