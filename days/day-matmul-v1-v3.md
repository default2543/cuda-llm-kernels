# Matmul v1 to v3: naive, coalesced, tiled (milestone 3)

**Done when:** `bench_matmul.py` prints `OK` for `matmul_v1`, `matmul_v2` and `matmul_v3` at all three sizes, and v3 is clearly faster than v2.

You write the three kernel bodies in `kernels/matmul.cu`. The CPU wrappers are already there. Do them in order: v2 is a small edit of v1, and v3 reuses v2's mapping.

**Reading:** PMPP chapter 5 (memory bandwidth, coalescing, tiling).

---

## 1. What matmul computes

`C = A x B`, where A is M x K, B is K x N and C is M x N. Each element of C is one row of A times one column of B, added up:

```
C[row][col] = A[row][0]*B[0][col] + A[row][1]*B[1][col] + ... + A[row][K-1]*B[K-1][col]
```

Small example:

```
A = 1 2     B = 5 6     C[0][0] = 1*5 + 2*7 = 19
    3 4         7 8     C = 19 22
                            43 50
```

In all three versions, **one thread computes one element of C**, and one 32 x 32 block of threads computes one 32 x 32 square of C.

The matrices are stored flat, one row after another, so `B[k][col]` is `B[k * N + col]`. Moving one column right moves 1 float. Moving one row down moves a whole row of floats.

## 2. Why naive matmul is slow

Every element of C reads K values from A and K from B. Over all of C, each element of A is read **N times** and each element of B is read **M times**.

**Arithmetic intensity** is how much math you do per byte you move:

```
arithmetic intensity = floating-point operations / bytes moved
```

For square matrices with N = 4096, counting every read as a trip to GPU memory:

| | Bytes moved | Work | Intensity |
| --- | --- | --- | --- |
| Naive | 2 x N³ x 4 = 550 GB | 2 x N³ = 137 GFLOP | **0.25** FLOP/byte |
| Ideal: read A and B once, write C once | 3 x N² x 4 = 0.2 GB | the same 137 GFLOP | N/6 = **683** FLOP/byte |

The matrices are only 67 MB each, but the naive version asks for 550 GB of reads.

Now compare that with what a T4 can do: 8,100 GFLOP/s of math and 320 GB/s of memory. It needs 8100 / 320 = **about 25 FLOP/byte** to keep the math units busy. At 0.25, the naive version is about 100 times short, so memory limits it to 0.25 x 320 = 80 GFLOP/s, or 1% of peak.

That's the worst case. The L1 and L2 caches catch many of the repeated reads, so your measured number may be higher.

This is the big difference from `vector_add`. There, each number was used once, so nothing could be saved. Here, each number is used thousands of times, so nearly all of the traffic can be avoided.

## 3. v1 vs v2: which way does the warp walk?

A warp is 32 threads with consecutive `threadIdx.x` and the same `threadIdx.y`. So whatever you attach to `threadIdx.x` is the direction the warp walks.

Memory arrives in pieces of 32 bytes, which is 8 floats. A read is **coalesced** when the warp's threads want neighboring floats, so a few pieces serve all of them.

Example with a pretend warp of 4 threads, 8 x 8 matrices, at `k = 0`. The numbers are positions in the flat array:

**v1: `threadIdx.x` is the row**

```
                 T0   T1   T2   T3
(row, col)      0,0  1,0  2,0  3,0
A[row][0]         0    8   16   24    4 different pieces, 1 float used from each
B[0][col]         0    0    0    0    all the same float
C[row][col]       0    8   16   24    4 different pieces
```

**v2: `threadIdx.x` is the column**

```
                 T0   T1   T2   T3
(row, col)      0,0  0,1  0,2  0,3
A[row][0]         0    0    0    0    all the same float
B[0][col]         0    1    2    3    1 piece, neighbors
C[row][col]       0    1    2    3    1 piece, neighbors
```

Note which matrix is the problem in v1: it's **A** (and C), not B. The warp runs down the rows, so its reads of A are a whole row apart.

For a real warp of 32 at one step of the k loop:

| | Pieces for A | Pieces for B | Total |
| --- | --- | --- | --- |
| v1 | 32 | 1 | 33 |
| v2 | 1 | 4 | 5 |

The math is identical. Only the order of the threads changed.

## 4. v3: tiling with shared memory

v2 wastes less of each read, but it still makes far too many of them. Look at one block:

- The 32 threads along a row all read the same `A[row][k]`.
- The 32 threads down a column all read the same `B[k][col]`.

So the block asks for each value 32 times. In v3, it loads each value **once** into shared memory, and all 32 threads read it from there.

A whole row of A won't fit in shared memory, so the block works through K in chunks of 32:

```
         A (M x K)                    B (K x N)                  C (M x N)

          k0                             my cols
      +---+--+---------+             +-----+--+----+          +-----+--+----+
      |   |  |         |             |     |  |    |          |     |  |    |
my    +---+--+---------+         k0  +-----+--+----+    my    +-----+--+----+
rows  |   |As| ------> |             |     |Bs|    |    rows  |     |##|    |
      +---+--+---------+             +-----+--+----+          +-----+--+----+
      |   |  |         |             |     | | |   |          |     |  |    |
      +---+--+---------+             |     | v |   |          +-----+--+----+
                                     +-----+--+----+
      As slides right                Bs slides down           ## = my block's square
```

For each chunk, the block does this:

1. **Load** As and Bs. There are 1024 threads and 1024 slots per tile, so each thread loads one value into each.
2. **Wait** (`__syncthreads()`).
3. **Multiply.** Each thread adds 32 products to its total, using its row of As and its column of Bs.
4. **Wait** again, then move to the next chunk.

Why two waits? It's the rule from `block_reduce`: you need a sync when one thread reads what another thread wrote.

| | Without it |
| --- | --- |
| First wait | You read a slot **before** its new value is written |
| Second wait | A fast thread overwrites a slot **while** a slow thread still needs the old value |

**What it saves:** each value is loaded once per block, not 32 times. Traffic drops from 550 GB to 17 GB, and intensity rises from 0.25 to 8 FLOP/byte.

## 5. Fill it in

Follow the numbered TODOs in `kernels/matmul.cu`. Think about these as you go:

- Why add into a local `float`, and not straight into `C[row][col]`?
- In v3, why is it safe to store 0 for slots past the edge of A or B?
- In v3, why can't a thread whose `row` is past the end of C just `return` at the top?

## 6. Make predictions

Write these down before you run anything:

1. How many times faster is v2 than v1?
2. How many times faster is v3 than v2?
3. What % of cuBLAS does v3 reach?

## 7. Run it in Colab

Commit and push from your laptop first. Then, in Colab with a T4 GPU:

```
%cd /content/cuda-llm-kernels
!git pull
!pip install -q ninja
!python bench/bench_matmul.py
```

If the session has reset, clone the repo again first.

You can run it after each version. Unfinished ones print `FAIL` and the script carries on. The 4096 rows can take a few minutes for v1 and v2.

| What you see | Likely cause |
| --- | --- |
| `FAIL ... max abs error nan` | The kernel hasn't written some of C (expected while it's still TODO) |
| `FAIL` with an ordinary number | Wrong index, or in v3 a missing `__syncthreads()` |
| v3 gives a different error on each run | Almost certainly a race: check both syncs |
| It hangs | In v3, some threads skip a `__syncthreads()` |

**One extra check.** Every size in the benchmark is square and a multiple of 32. That can't catch mixing up M, N and K, or a missing bounds check. Once all three print `OK`, try an awkward shape:

```
!cd bench && python -c "import torch; from harness import load_kernel; e = load_kernel('matmul'); A = torch.randn(70, 100, device='cuda'); B = torch.randn(100, 45, device='cuda'); print([torch.allclose(f(A, B), A @ B, rtol=1e-3, atol=1e-2) for f in (e.matmul_v1, e.matmul_v2, e.matmul_v3)])"
```

You want `[True, True, True]`.

---

<details>
<summary><b>Solution: v1</b> (try it yourself first)</summary>

```cuda
    const int row = blockIdx.x * 32 + threadIdx.x;
    const int col = blockIdx.y * 32 + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    float total = 0.0f;
    for (int k = 0; k < K; k++) {
        total += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = total;
```

**Why a local `float`?** `total` lives in a register. Adding into `C[row * N + col]` could read and write global memory at every step of the loop. C also starts out as garbage, so you'd have to set it to 0 first.

Returning early is fine here because v1 has no `__syncthreads()`.

</details>

<details>
<summary><b>Solution: v2</b> (try it yourself first)</summary>

```cuda
    const int row = blockIdx.y * 32 + threadIdx.y;
    const int col = blockIdx.x * 32 + threadIdx.x;
    if (row >= M || col >= N) {
        return;
    }

    float total = 0.0f;
    for (int k = 0; k < K; k++) {
        total += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = total;
```

Only the first two lines changed.

**Prediction 1 (v1 to v2).** By the count in section 3, v1 fetches 33 pieces for every 5 in v2, so about **6.6 times** is the most you'd expect from that alone. The real gap is probably smaller: the 7 unused floats in each piece of A are exactly what the warp needs for the next 7 values of `k`, so if the piece is still in cache, it isn't wasted.

</details>

<details>
<summary><b>Solution: v3</b> (try it yourself first)</summary>

```cuda
    // TODO 1
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float total = 0.0f;

    // TODO 2
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // TODO 3
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + (k0 + tx)] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;

        // TODO 4
        __syncthreads();

        // TODO 5
        for (int k = 0; k < TILE; k++) {
            total += As[ty][k] * Bs[k][tx];
        }

        // TODO 6
        __syncthreads();
    }

    // TODO 7
    if (row < M && col < N) {
        C[row * N + col] = total;
    }
```

**The questions in section 5**

- Storing 0 past the edge is safe because those products add 0 to the total.
- A thread whose `row` is past the end of C still loads a value into Bs that other threads need. It also has to reach every `__syncthreads()`, or the rest of the block could wait forever.

**Predictions 2 and 3.** These are estimates, not measurements, so trust your own numbers over them.

- **The memory limit is now much higher.** 8 FLOP/byte x 320 GB/s = 2,560 GFLOP/s, about 32% of the T4's peak.
- **Shared memory becomes the next limit.** Each multiply-add needs two loads from shared memory. A T4 SM can start about 16 loads per clock but 64 multiply-adds per clock, so the loads can feed only about 8 of the 64. That's about 12% of peak, or roughly 1,000 GFLOP/s.
- **v2 to v3:** against v2's uncached limit, the gap could be 10 times or more. If L1 catches many of v2's repeated reads, it will be a lot smaller, because the cache is then doing part of what your tiles do.
- **v3 vs cuBLAS:** somewhere around 10 to 25% is a reasonable guess. cuBLAS is heavily tuned and gets much closer to peak.

The remaining gap is what v4 (register blocking) goes after: fewer shared-memory loads per multiply.

</details>
