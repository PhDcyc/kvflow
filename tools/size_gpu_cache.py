"""Size a paged KV cache from a real CUDA device and model geometry."""

from __future__ import annotations

import argparse
import json
from math import floor
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--usable-fraction", type=float, default=0.90)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.layers, args.kv_heads, args.head_dim, args.block_tokens) <= 0:
        parser.error("model and block dimensions must be positive")
    if not 0 < args.usable_fraction <= 1:
        parser.error("--usable-fraction must be in (0, 1]")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU cache sizing")
    dtype = getattr(torch, args.dtype)
    properties = torch.cuda.get_device_properties(0)
    element_bytes = torch.empty((), dtype=dtype).element_size()
    bytes_per_token = 2 * args.layers * args.kv_heads * args.head_dim * element_bytes
    bytes_per_block = bytes_per_token * args.block_tokens
    usable_bytes = floor(properties.total_memory * args.usable_fraction)
    total_blocks = usable_bytes // bytes_per_block

    sample = torch.empty(
        (2, args.layers, args.block_tokens, args.kv_heads, args.head_dim),
        dtype=dtype,
        device="cuda",
    )
    sample_bytes = sample.nelement() * sample.element_size()
    if sample_bytes != bytes_per_block:
        raise AssertionError("analytical and allocated block sizes disagree")

    report = {
        "schema_version": 1,
        "evidence_level": "hardware_sized",
        "gpu": properties.name,
        "total_gpu_memory_bytes": properties.total_memory,
        "usable_fraction": args.usable_fraction,
        "dtype": args.dtype,
        "model_geometry": {
            "layers": args.layers,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
        },
        "block_tokens": args.block_tokens,
        "bytes_per_token": bytes_per_token,
        "bytes_per_block": bytes_per_block,
        "verified_allocation_bytes": sample_bytes,
        "total_blocks": total_blocks,
        "token_capacity": total_blocks * args.block_tokens,
        "scope": "Capacity bound before runtime, weights, activations and allocator metadata.",
    }
    payload = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
