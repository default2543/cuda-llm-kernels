"""Milestone 1: sum reduction, three versions. Run from the repo root:

    python bench/bench_reduce.py

Versions you have not written yet are skipped. Watch GB/s climb from
sum_atomic -> sum_shared -> sum_shuffle.

Inputs are uniform in [0, 1) so the sum is large and positive, which keeps
the relative-error check meaningful. Float32 sums in a different order than
PyTorch's, so the tolerance is looser than usual (rtol=1e-2).
"""

import torch

from harness import bench, load_kernel

ext = load_kernel("reduce_sum")

for n in [1 << 20, 1 << 22]:
    x = torch.rand(n, device="cuda")
    for version in ["sum_atomic", "sum_shared", "sum_shuffle"]:
        fn = getattr(ext, version)
        bench(
            version,
            lambda: fn(x),
            lambda: x.sum().reshape(1),
            bytes_moved=n * 4,
            label=f"n={n}",
            rtol=1e-2,
        )
    bench(
        "torch_sum",
        lambda: x.sum().reshape(1),
        lambda: x.sum().reshape(1),
        bytes_moved=n * 4,
        label=f"n={n}",
    )
