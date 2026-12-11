"""Benchmark harness: correctness check, timing, throughput, CSV log.

Every kernel goes through `bench()`:
  1. run your kernel and the PyTorch reference, assert they match
  2. warm up, time `iters` runs with CUDA events, take the median
  3. print time, GFLOP/s and/or GB/s, and % of the GPU's peak
  4. append a row to bench/results.csv (used later for README charts)

Kernels are compiled from kernels/<name>.cu with torch's JIT extension
loader, so there is no separate build step.
"""

from __future__ import annotations

import csv
import statistics
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from gpu_specs import peak_for

ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = ROOT / "kernels"
RESULTS_CSV = ROOT / "bench" / "results.csv"

CSV_FIELDS = [
    "timestamp", "gpu", "kernel", "label", "ms",
    "gflops", "gbps", "pct_peak_flops", "pct_peak_bw",
]


def load_kernel(name: str, extra_cuda_cflags: list[str] | None = None):
    """Compile (once, cached) and import kernels/<name>.cu."""
    return load(
        name=name,
        sources=[str(KERNELS_DIR / f"{name}.cu")],
        # -lineinfo lets Nsight Compute map stalls back to source lines.
        extra_cuda_cflags=["-O3", "-lineinfo"] + (extra_cuda_cflags or []),
        verbose=False,
    )


def time_fn(fn, warmup: int = 10, iters: int = 100) -> float:
    """Median runtime of fn() in milliseconds, timed with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _log(row: dict) -> None:
    new_file = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def bench(
    kernel: str,
    fn,
    ref_fn,
    *,
    flops: float | None = None,
    bytes_moved: float | None = None,
    label: str = "",
    rtol: float = 1e-3,
    atol: float = 1e-3,
    iters: int = 100,
):
    """Check fn() against ref_fn(), then time fn() and log the result.

    flops        floating-point ops per call (compute-heavy kernels)
    bytes_moved  bytes read + written per call (memory-heavy kernels)
    Returns the median time in ms, or None if the kernel is not implemented.
    """
    name = f"{kernel} [{label}]" if label else kernel

    try:
        out = fn()
    except RuntimeError as e:
        if "not implemented" in str(e).lower():
            print(f"SKIP  {name}: not implemented yet")
            return None
        raise
    torch.cuda.synchronize()

    ref = ref_fn()
    if not torch.allclose(out, ref, rtol=rtol, atol=atol):
        max_err = (out - ref).abs().max().item()
        raise AssertionError(f"{name}: WRONG ANSWER (max abs error {max_err:.3e})")

    ms = time_fn(fn, iters=iters)
    secs = ms * 1e-3

    gpu = torch.cuda.get_device_name(0)
    peak_tflops, peak_gbps = peak_for(gpu)

    gflops = flops / secs / 1e9 if flops else None
    gbps = bytes_moved / secs / 1e9 if bytes_moved else None
    pct_flops = 100 * gflops / (peak_tflops * 1e3) if gflops and peak_tflops else None
    pct_bw = 100 * gbps / peak_gbps if gbps and peak_gbps else None

    parts = [f"OK    {name:<40} {ms:9.4f} ms"]
    if gflops is not None:
        parts.append(f"{gflops:9.1f} GFLOP/s")
        if pct_flops is not None:
            parts.append(f"({pct_flops:5.1f}% peak)")
    if gbps is not None:
        parts.append(f"{gbps:8.1f} GB/s")
        if pct_bw is not None:
            parts.append(f"({pct_bw:5.1f}% peak)")
    print("  ".join(parts))

    _log({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu,
        "kernel": kernel,
        "label": label,
        "ms": f"{ms:.5f}",
        "gflops": f"{gflops:.2f}" if gflops is not None else "",
        "gbps": f"{gbps:.2f}" if gbps is not None else "",
        "pct_peak_flops": f"{pct_flops:.2f}" if pct_flops is not None else "",
        "pct_peak_bw": f"{pct_bw:.2f}" if pct_bw is not None else "",
    })
    return ms
