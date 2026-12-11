"""Milestone 1: vector add. Run from the repo root:

    python bench/bench_vector_add.py

Vector add is pure memory traffic (read a, read b, write c), so the number
to watch is GB/s as a % of peak bandwidth.
"""

import torch

from harness import bench, load_kernel

ext = load_kernel("vector_add")

for n in [1 << 20, 1 << 24, 1 << 26]:
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    bench(
        "vector_add",
        lambda: ext.vector_add(a, b),
        lambda: a + b,
        bytes_moved=3 * n * 4,  # 2 reads + 1 write, 4 bytes each
        label=f"n={n}",
    )
    # Same op in PyTorch, as a reference point.
    bench(
        "torch_add",
        lambda: a + b,
        lambda: a + b,
        bytes_moved=3 * n * 4,
        label=f"n={n}",
    )
