# cuda-llm-kernels

Hand-written CUDA kernels for GPT-2 inference, benchmarked against cuBLAS and PyTorch.

> Work in progress: winter break 2026–27. Results and charts go here as milestones land.

## Milestones

- [ ] 1. CUDA basics: vector add, sum reduction (atomics → shared memory → warp shuffles)
- [ ] 2. Softmax (two-pass and online), LayerNorm, GELU + bias
- [ ] 3. Matmul v1–v5: naive → coalesced → shared-memory tiling → register blocking → vectorized
- [ ] 4. GEMV for decode, plus a roofline comparison with matmul
- [ ] 5. Attention: naive from my own kernels, then fused single-query decode attention
- [ ] 6. GPT-2 small decode loop running on these kernels, tokens/sec vs PyTorch

## Quick start

Needs an NVIDIA GPU. Colab's free T4 works for milestones 1–4.

```bash
pip install -r requirements.txt
python bench/bench_vector_add.py   # should print OK rows with GB/s
python bench/bench_reduce.py       # sum_shared / sum_shuffle are skipped until written
```

On Colab: Runtime → Change runtime type → T4 GPU, then in a cell:

```
!git clone <your repo url> && cd cuda-llm-kernels && pip install -r requirements.txt
!cd cuda-llm-kernels && python bench/bench_vector_add.py
```

The first run of each kernel takes a minute while it compiles; later runs use the cache.

## Layout

```
kernels/   one .cu file per op; each has a kernel, a host wrapper and a PYBIND11 binding
bench/     harness.py (correctness + timing + CSV), one bench_<op>.py per op, gpu_specs.py, plot_results.py
ext/       milestone 6: the combined extension the GPT-2 loop imports
gpt2/      milestone 6: GPT-2 small decode loop with a KV cache
```

## Adding a kernel

1. Copy `kernels/vector_add.cu` to `kernels/<op>.cu` and write the kernel.
2. Copy `bench/bench_vector_add.py` to `bench/bench_<op>.py`. Pass the PyTorch reference as `ref_fn`
   and `flops=` or `bytes_moved=` so the harness can report % of peak.
3. Run it. It must print `OK` before any speed number counts.

## Debugging and profiling

```bash
compute-sanitizer python bench/bench_<op>.py          # out-of-bounds reads, races
ncu --set full -o profile python bench/bench_<op>.py   # Nsight Compute report
```

Set `iters` low (for example `bench(..., iters=5)`) while profiling so the report stays small.

## Results

_Filled in as milestones land. Generate charts with `python bench/plot_results.py [kernel filter]`._

| Kernel | GPU | Result |
| --- | --- | --- |
| | | |
