"""Milestone 1: vector add. Run from the repo root:

    python bench/bench_vector_add.py

Vector add is pure memory traffic (read a, read b, write c), so the number
to watch is GB/s as a % of peak bandwidth.

Day 2 sweeps:
  - one-thread-per-element kernel at block sizes 64..1024
  - grid-stride kernel at a fixed 256 threads/block, varying the block count
    (the T4 has 40 SMs, so 40 blocks = 1 block per SM)
"""

import torch

from harness import bench, load_kernel

ext = load_kernel("vector_add")

THREADS = [64, 128, 256, 512, 1024]
STRIDED_BLOCKS = [40, 80, 160, 320, 640]

for n in [1 << 20, 1 << 24, 1 << 26]:
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    bytes_moved = 3 * n * 4  # 2 reads + 1 write, 4 bytes each
    print(f"\n--- n = {n:,} ---")

    # Same op in PyTorch, as a reference point.
    bench(
        "torch_add",
        lambda: a + b,
        lambda: a + b,
        bytes_moved=bytes_moved,
        label=f"n={n}",
    )

    # One thread per element, sweeping block size.
    # T=T binds the current value; a bare `lambda: ...T...` would see only the last T.
    for T in THREADS:
        bench(
            "vector_add",
            lambda T=T: ext.vector_add(a, b, threads=T),
            lambda: a + b,
            bytes_moved=bytes_moved,
            label=f"n={n} threads={T}",
        )

    # Grid-stride loop, fixed 256 threads/block, sweeping block count.
    for B in STRIDED_BLOCKS:
        bench(
            "vector_add_strided",
            lambda B=B: ext.vector_add_strided(a, b, blocks=B, threads=256),
            lambda: a + b,
            bytes_moved=bytes_moved,
            label=f"n={n} blocks={B}",
        )
