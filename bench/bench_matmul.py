"""Milestone 3: matmul v1 to v3 against cuBLAS. Run from the repo root:

    python bench/bench_matmul.py

Versions that are still TODO print FAIL and the script moves on to the next one.

The column to watch is GFLOP/s. One element of C takes K multiplies and K adds,
so the whole product is 2*M*N*K floating-point operations.
"""

import torch

from harness import bench, load_kernel

# Keep PyTorch in full float32, so the comparison is like for like. A T4 has no
# TF32 anyway; this only matters on newer GPUs (Ampere and later, e.g. A10, L4).
torch.backends.cuda.matmul.allow_tf32 = False

ext = load_kernel("matmul")

# The naive versions get slow at large sizes, so time them fewer times there.
# (The harness also does 10 warmup calls per row.)
ITERS = {1024: 100, 2048: 20, 4096: 5}


def run(kernel, fn, A, B):
    M, K = A.shape
    N = B.shape[1]

    # Output memory is uninitialized, and PyTorch reuses freed memory. Without
    # this, an unfinished kernel could be handed an old, correct torch.matmul
    # result and pass. Fill the memory it's about to get with nan first.
    poison = torch.full((M, N), float("nan"), device="cuda")
    del poison

    try:
        bench(
            kernel,
            lambda: fn(A, B),
            lambda: torch.matmul(A, B),
            flops=2 * M * N * K,
            label=f"n={N}",
            rtol=1e-3,
            atol=1e-2,
            iters=ITERS[N],
        )
    except AssertionError as e:
        print(f"FAIL  {e}")


for n in ITERS:
    A = torch.randn(n, n, device="cuda")
    B = torch.randn(n, n, device="cuda")
    run("matmul_v1", ext.matmul_v1, A, B)
    run("matmul_v2", ext.matmul_v2, A, B)
    run("matmul_v3", ext.matmul_v3, A, B)
    run("cublas", torch.matmul, A, B)  # torch.matmul calls cuBLAS on the GPU
