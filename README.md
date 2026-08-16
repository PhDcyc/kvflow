# KVFlow

[![CI](https://github.com/PhDcyc/kvflow/actions/workflows/ci.yml/badge.svg)](https://github.com/PhDcyc/kvflow/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An educational **paged KV-cache simulator** for LLM serving. KVFlow models block allocation, prefix sharing, copy-on-write behavior, internal fragmentation and eviction without requiring a GPU.

## Why this is AI Infra

Autoregressive serving keeps key/value tensors for every live token. A contiguous allocator wastes memory when requests have different lengths and makes growth expensive. Paged caches split that state into fixed-size blocks so a scheduler can grow, share and evict sequences cheaply.

```mermaid
flowchart LR
    A[Request prompt] --> B[Prefix lookup]
    B -->|hit| C[Increment shared block refs]
    B -->|miss| D[Allocate free blocks]
    C --> E[Append decode tokens]
    D --> E
    E --> F[Copy on write]
    F --> G[Evict and recycle]
```

KVFlow makes those state transitions inspectable. It is a simulator, not a CUDA KV-cache implementation.

## Features

- Fixed-size physical block allocator with deterministic reuse
- Block-aligned prefix sharing between sequences
- Automatic longest-resident-prefix lookup with deterministic tie-breaking
- Reference counting and safe eviction
- Incremental decode-token appends
- Out-of-block admission failures
- Metrics for logical tokens, physical tokens, sharing savings and fragmentation
- JSON workload runner for repeatable experiments

## Quick start

```bash
python -m pip install -e .
python -m kvflow.cli examples/workload.json
```

Example output:

```text
step  action  used  free  logical  stored  sharing_saved  fragmentation
1     add     2     6     6        6       0              2
2     add     3     5     11       7       4              5
3     append  3     5     14       10      4              2
4     remove  2     6     8        8       0              0
```

## Python API

```python
from kvflow import PagedKVCache

cache = PagedKVCache(total_blocks=8, block_size=4)
cache.add_sequence("chat-a", [1, 2, 3, 4, 5, 6])
cache.add_sequence("chat-b", [1, 2, 3, 4, 9], auto_share_prefix=True)
cache.append_tokens("chat-b", [10, 11])
print(cache.stats())
cache.remove_sequence("chat-a")
```

Prefix sharing is deliberately block-aligned: a four-token common prefix shares one physical block when the block size is four. This mirrors the constraint that production paged-cache engines reason in physical cache blocks.

`find_prefix(tokens)` exposes the lookup decision before admission. Automatic mode chooses the resident sequence with the longest complete-block match and uses sequence id as a stable tie-break, so workload replays remain deterministic.

## GPU-backed cache sizing

Turn model geometry and the detected GPU memory into a block-capacity bound:

```bash
python tools/size_gpu_cache.py \
  --layers 32 --kv-heads 8 --head-dim 128 --block-tokens 16 \
  --output results/rtx4090-capacity.json
```

The tool creates one real CUDA KV block, verifies its allocated byte count against the analytical formula and records the detected device memory. The reported capacity is an upper bound before weights, activations, runtime reserve and allocator metadata.

The checked-in [RTX 4090 capacity probe](results/rtx4090-capacity.json) used a 32-layer, 8-KV-head FP16 geometry with 16-token blocks:

| Verified block size | Usable-memory fraction | Block capacity | Token capacity |
|---:|---:|---:|---:|
| 2,097,152 bytes | 90% of 25,250,627,584 bytes | 10,836 | 173,376 |

The allocation measurement validates the per-block accounting. The total capacity remains a pre-runtime upper bound, not a claim that a serving engine can devote the entire budget to KV cache.

A [geometry sweep](results/rtx4090-geometry-sweep.json) shows how capacity tracks KV-head count and depth on the same 24 GB device: Qwen2.5-0.5B (2 KV heads) fits ~925k tokens, Llama3-8B (8 KV heads) ~173k, and Llama3-70B (80 layers × 8 heads) ~69k before any weight or activation reserve. This is the raw paged-cache bound; a real deployment subtracts weights and runtime memory first.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover explicit and automatic prefix sharing, reference-counted eviction, fragmentation, transactional admission failure and deterministic block reuse. CI runs the suite on Python 3.10–3.13.

## Scope

KVFlow focuses on allocator correctness and memory accounting. It does not model tensor layout, CUDA kernels, attention latency, multi-GPU cache transfer or numerical values inside real K/V tensors.

## License

MIT
