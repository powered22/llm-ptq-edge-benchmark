"""Pre-flight check for the AutoAWQ speed test on the Jetson. Run before benchmark_hf_jetson.sh ... awq.

Prints whether AutoAWQ imports, whether its compiled CUDA kernels (awq_ext) are present, and, if a
checkpoint path is given, whether it loads and how fast a short generate runs.

  python3 scripts/jetson/check_autoawq.py [<autoawq-checkpoint-dir> [nofuse]]
"""
import importlib.util
import sys
import time


def main():
    import torch
    print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}")
    try:
        import awq
        print(f"autoawq {getattr(awq, '__version__', 'unknown')}")
    except Exception as e:
        print(f"FAIL: cannot import awq: {e!r}")
        return 1
    ext = importlib.util.find_spec("awq_ext")
    print("awq_ext (compiled CUDA kernels):", "found" if ext else "MISSING (slower fallback path would be measured)")
    if len(sys.argv) < 2:
        return 0
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    path = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(path)
    fuse = not (len(sys.argv) > 2 and sys.argv[2] == "nofuse")
    print(f"fuse_layers={fuse}")
    model = AutoAWQForCausalLM.from_quantized(path, fuse_layers=fuse)
    ids = tok("The weather in the mountains", return_tensors="pt").input_ids.cuda()
    model.generate(ids, max_new_tokens=4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=32, min_new_tokens=32, do_sample=False)
    torch.cuda.synchronize()
    print(f"32 tokens in {time.perf_counter() - t0:.2f} s; torch alloc {torch.cuda.memory_allocated() / 2**20:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
