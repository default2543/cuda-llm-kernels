# Softmax, two-pass version (milestone 2)

**Done when:** `bench_softmax.py` prints `OK` for `softmax` on all three shapes.

You write the body of `softmax_kernel` in `kernels/softmax.cu`. The helpers and the CPU function are already there.

---

## 1. What softmax is

Softmax turns a row of numbers into probabilities: every output is between 0 and 1, and the row adds up to 1. Bigger inputs get bigger shares. You take `exp` of each number, then divide by the sum of all the `exp`s. GPT-2 uses it in attention, to decide how much each token looks at the others, and at the end, to turn scores into next-token probabilities.

Worked example, with the max already subtracted (the next section explains why):

| | | | | | |
| --- | --- | --- | --- | --- | --- |
| `x` | 1 | 2 | 3 | 4 | max `m` = 4 |
| `x - m` | -3 | -2 | -1 | 0 | |
| `exp(x - m)` | 0.0498 | 0.1353 | 0.3679 | 1.0000 | sum `s` = 1.5530 |
| `y` (divide by `s`) | 0.0321 | 0.0871 | 0.2369 | 0.6439 | adds up to 1 |

## 2. Why subtract the max

`expf` overflows float32 above about 88.7. For `x = [100, 101, 102]`, every `expf` returns `inf`, and `inf / inf` is `nan`.

Subtracting the max first gives `[-2, -1, 0]`, so the largest `expf` is exactly 1 and nothing overflows. The answer is the same, because `exp(x - m) = exp(x) / exp(m)`, and the `exp(m)` cancels between the top and the bottom.

## 3. The layout: one block per row

Each row is its own softmax, so each row gets its own block of 256 threads. Blocks never need to talk to each other.

Within a row, the threads share the columns with a **block-stride loop**:

```
for (int c = threadIdx.x; c < cols; c += blockDim.x)
```

With a pretend block of 4 threads and 10 columns:

```
column:   0  1  2  3 | 4  5  6  7 | 8  9
thread:   T0 T1 T2 T3| T0 T1 T2 T3| T0 T1
```

It's the loop from `vector_add_strided` with a different stride. There, all the blocks shared one array, so each thread jumped by `blockDim.x * gridDim.x`. Here, one block has the whole row to itself, so it jumps by `blockDim.x`.

At the top of the kernel, `x` and `y` are already moved to this block's row, so `x[c]` means column `c` of your row.

## 4. The four TODOs

1. **Local max.** Each thread finds the max over its own columns, using the loop above.
2. **Block max.** `m = block_reduce<true>(local_max)`.
3. **Sum.** Each thread adds up `expf(x[c] - m)` over its columns, then `s = block_reduce<false>(local_sum)`.
4. **Write.** Each thread writes `y[c] = expf(x[c] - m) / s` for its columns.

`block_reduce` is your `sum_shuffle` fold with one addition: it hands the result to **every** thread, not just thread 0.

Think about these before you write:

- What should `local_max` start at? Try a row where every number is negative.
- If `cols` is 100, threads 100 to 255 have no columns. What do they pass to `block_reduce`, and why must they still call it?
- Why does every thread need `m` and `s`?

## 5. Make a prediction

> My kernel reads `x` three times. What's the best effective GB/s I can hope for vs. peak?

The benchmark counts the **ideal** traffic: read `x` once, write `y` once. Count what your kernel really moves, then compare. Write your number down before you run it.

## 6. Run it in Colab

Commit and push from your laptop first. Then, in Colab with a T4 GPU:

```
%cd /content/cuda-llm-kernels
!git pull
!pip install -q ninja
!python bench/bench_softmax.py
```

If the session has reset, clone the repo again first.

| What you see | Likely cause |
| --- | --- |
| `WRONG ANSWER` with everything still TODO | Expected: the kernel doesn't write `y` yet |
| `WRONG ANSWER (max abs error nan)` | The max isn't being subtracted, or `s` is 0 |
| It hangs | Some threads skip a `block_reduce` call |

---

<details>
<summary><b>Solution</b> (try it yourself first)</summary>

Replace the four TODOs in `softmax_kernel` with:

```cuda
    // TODO 1
    float local_max = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, x[c]);
    }

    // TODO 2
    const float m = block_reduce<true>(local_max);

    // TODO 3
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += expf(x[c] - m);
    }
    const float s = block_reduce<false>(local_sum);

    // TODO 4
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        y[c] = expf(x[c] - m) / s;
    }
```

**The questions in section 4**

- `local_max` starts at `-INFINITY`. Starting at 0 gives the wrong max for a row of all negatives.
- Threads with no columns pass their starting values, `-INFINITY` and `0`, which don't change the result. They must still call `block_reduce`, because it contains a `__syncthreads()` that waits for every thread in the block.
- Every thread writes its own columns of `y`, and that calculation uses both `m` and `s`.

**The prediction**

The kernel makes 4 trips over the data: 3 reads of `x` and 1 write of `y`. The benchmark counts only 2. So even with memory running flat out, the reported number tops out at 2/4 = **50% of peak, or 160 GB/s** on a T4. Your `vector_add` reached about 80% of peak in practice, so about 40%, or **128 GB/s**, is more realistic.

That assumes every read goes all the way to GPU memory. Short rows may beat it, because the second and third reads can come from cache. With 1024 columns, a row is only 4 KB. With 32768 columns, it's 128 KB, and the rows being worked on at any moment no longer fit in the T4's 4 MB L2 cache.

</details>
