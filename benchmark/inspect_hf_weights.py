"""Check how an HF checkpoint holds its weights on the Jetson after loading.

Loads the model exactly like benchmark_hf_jetson.py, then reports:
  - system RAM in use before import, after load (settled) and after one short generate
  - torch CUDA memory currently allocated after load (not the peak)
  - parameter + buffer bytes grouped by dtype
  - the class and tensors (name, dtype, shape) of the first q_proj module
If a W4A16 checkpoint shows int32/uint8 packed tensors and ~4-bit-sized bytes, the weights stay
compressed in memory; if q_proj holds a float16 `weight` of full shape, they were restored to 16 bits.

Usage (repo root):
  python benchmark/inspect_hf_weights.py --model-path <ckpt> --out results/inspect_<name>.json
"""
import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_hf_jetson import build_inputs, load_model, read_meminfo, used_mb  # noqa: E402


def tensor_bytes_by_dtype(model):
    out = defaultdict(int)
    for t in list(model.parameters()) + list(model.buffers()):
        out[str(t.dtype)] += t.numel() * t.element_size()
    return {k: round(v / 1e6, 1) for k, v in sorted(out.items())}


def first_qproj(model):
    for name, mod in model.named_modules():
        if name.endswith("q_proj"):
            tensors = [(n, str(t.dtype), list(t.shape)) for n, t in
                       list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False))]
            return {"module": name, "class": type(mod).__name__, "tensors": tensors}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--method", default="fp16", help="same meaning as in benchmark_hf_jetson.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    before = used_mb(read_meminfo())
    model, tokenizer = load_model(args.model_path, args.method, True)
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)
    after_load = used_mb(read_meminfo())
    alloc_after_load = torch.cuda.memory_allocated() / 1e6

    inputs = build_inputs(tokenizer, next(model.parameters()).device)
    with torch.inference_mode():
        model.generate(**inputs, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)

    res = {
        "model_path": args.model_path,
        "ram_used_before_mb": round(before),
        "ram_delta_after_load_mb": round(after_load - before),
        "ram_delta_after_generate_mb": round(used_mb(read_meminfo()) - before),
        "cuda_allocated_after_load_mb": round(alloc_after_load, 1),
        "cuda_allocated_after_generate_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "tensor_mb_by_dtype": tensor_bytes_by_dtype(model),
        "first_q_proj": first_qproj(model),
    }
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
