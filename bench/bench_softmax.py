"""Milestone 2: softmax, two-pass version. Run from the repo root:

    python bench/bench_softmax.py

Stops with WRONG ANSWER until the TODOs in kernels/softmax.cu are filled in.

bytes_moved is the ideal traffic: read x once, write y once. The two-pass
kernel reads x three times, so expect its GB/s to look low next to vector_add.
"""

import torch

from harness import bench, load_kernel

ext = load_kernel("softmax")

for rows, cols in [(4096, 1024), (4096, 4096), (1024, 32768)]:
    x = torch.randn(rows, cols, device="cuda")
    bytes_moved = 2 * rows * cols * 4  # 1 read + 1 write, 4 bytes each
    label = f"{rows}x{cols}"

    # Keep this before the torch row. An unfinished kernel returns uninitialized
    # memory, which could be a leftover torch.softmax result and pass the check.
    bench(
        "softmax",
        lambda: ext.softmax(x),
        lambda: torch.softmax(x, dim=-1),
        bytes_moved=bytes_moved,
        label=label,
        rtol=1e-3,
        atol=1e-6,
    )
    # Same op in PyTorch, as a reference point.
    bench(
        "torch_softmax",
        lambda: torch.softmax(x, dim=-1),
        lambda: torch.softmax(x, dim=-1),
        bytes_moved=bytes_moved,
        label=label,
        rtol=1e-3,
        atol=1e-6,
    )
