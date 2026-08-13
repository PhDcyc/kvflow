# KVFlow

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
- Reference counting and safe eviction
- Incremental decode-token appends
- Out-of-block admission failures
- Metrics for logical tokens, physical tokens, sharing savings and fragmentation
- JSON workload runner for repeatable experiments

## Quick start

```bash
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
cache.add_sequence("chat-b", [1, 2, 3, 4, 9], share_prefix_with="chat-a")
cache.append_tokens("chat-b", [10, 11])
print(cache.stats())
cache.remove_sequence("chat-a")
```

Prefix sharing is deliberately block-aligned: a four-token common prefix shares one physical block when the block size is four. This mirrors the constraint that production paged-cache engines reason in physical cache blocks.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover prefix sharing, reference-counted eviction, fragmentation, admission failure and block reuse.

## Scope

KVFlow focuses on allocator correctness and memory accounting. It does not model tensor layout, CUDA kernels, attention latency, multi-GPU cache transfer or numerical values inside real K/V tensors.

## License

MIT
