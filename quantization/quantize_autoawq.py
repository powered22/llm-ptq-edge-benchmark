"""
quantize_autoawq.py — quantize a model with AutoAWQ's own AWQ implementation (x86 GPU machine).

Purpose: produce a checkpoint in AutoAWQ's GEMM format, which the fused 4-bit CUDA kernels can read.
The llm-compressor AWQ checkpoints (compressed-tensors format) cannot be loaded by AutoAWQ, so this is a
separate quantization run. Its quality is therefore NOT the quality of the paper's AWQ row and must be
evaluated separately before any speed number is paired with it.

Differences from quantization/quantize_awq_v2.py (llm-compressor):
  - AutoAWQ uses zero_point=True (asymmetric INT4); llm-compressor W4A16 is symmetric.
  - AutoAWQ joins the calibration texts and cuts them into blocks of --max-seq-length tokens.

python quantization/quantize_autoawq.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --output ./out/qwen2.5-0.5b-instruct-autoawq-w4 \
  --group-size 128
(use --group-size 64 for SmolLM2-360M)
"""
import argparse

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--num-calibration-samples", type=int, default=512)
    ap.add_argument("--max-seq-length", type=int, default=512)
    args = ap.parse_args()

    from awq import AutoAWQForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(args.model, trust_remote_code=True)

    # Same calibration source as the llm-compressor runs: wikitext-2 train, non-empty, seed 42.
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    ds = ds.shuffle(seed=42).select(range(args.num_calibration_samples))
    texts = [t.strip() for t in ds["text"]]

    quant_config = {"zero_point": True, "q_group_size": args.group_size, "w_bit": 4, "version": "GEMM"}
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=texts,
        max_calib_samples=args.num_calibration_samples,
        max_calib_seq_len=args.max_seq_length,
    )
    model.save_quantized(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"saved {args.output} with {quant_config}")


if __name__ == "__main__":
    main()
