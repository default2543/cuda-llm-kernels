// Milestone 2: softmax over the last dimension of a 2D tensor, two-pass version.
//
//   y[r][c] = exp(x[r][c] - m) / s
//       m = max of row r
//       s = sum over row r of exp(x[r][c] - m)
//
// One block handles one row. The helpers and the host wrapper are done;
// the body of softmax_kernel is TODO.
//
// Walkthrough: days/day-softmax.md
// Reading: PMPP ch. 10 (reduction).

#include <cmath>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// ---------------------------------------------------------------------------
// Warp helpers: fold 32 values into one with shuffles (as in sum_shuffle).
//
// All 32 lanes must call these together (mask 0xffffffff). Only LANE 0 gets
// the full result; the other lanes are left holding partial values.
// ---------------------------------------------------------------------------
__device__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off /= 2) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off /= 2) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// Block-wide reduction: every thread passes in one value, and EVERY thread
// gets back the max (IS_MAX = true) or sum (IS_MAX = false) over the block.
//
//   1. Each warp folds its own 32 values. Lane 0 has the warp's partial.
//   2. Lane 0 of each warp writes that partial to shared memory.
//   3. Wait until all the partials are written.
//   4. EVERY warp reads all the partials and folds them again. The work is
//      repeated in each warp, but it means each warp ends up with the answer
//      in its own lane 0. (sum_shuffle did this in warp 0 only, because only
//      thread 0 needed the result.)
//   5. Lane 0 broadcasts the answer to the other 31 lanes of its warp.
//
// Requirements:
//   - blockDim.x must be a multiple of 32. Otherwise the last warp is partly
//     empty, and shuffling with mask 0xffffffff is undefined behavior.
//   - Every thread in the block must call it. A call inside an `if` that only
//     some threads enter can hang at the __syncthreads().
//   - Do not call the SAME instantiation twice in a row without a
//     __syncthreads() in between. Both calls would share one `partials` array,
//     and there is no wait after step 4, so a fast warp could start the second
//     call and overwrite a partial that a slow warp is still reading.
//     block_reduce<true> followed by block_reduce<false> is fine: each
//     instantiation has its own `partials`.
// ---------------------------------------------------------------------------
template <bool IS_MAX>
__device__ float block_reduce(float v) {
    __shared__ float partials[32];  // one slot per warp; 1024 threads = 32 warps at most

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int num_warps = blockDim.x / 32;
    // The value that changes nothing: max(v, -inf) == v, and v + 0 == v.
    const float identity = IS_MAX ? -INFINITY : 0.0f;

    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);  // step 1
    if (lane == 0) {
        partials[warp] = v;                                // step 2
    }
    __syncthreads();                                       // step 3

    v = (lane < num_warps) ? partials[lane] : identity;    // step 4
    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);

    return __shfl_sync(0xffffffff, v, 0);                  // step 5
}

// ---------------------------------------------------------------------------
// Softmax, two passes over the row: one for the max, one for the sum. Then a
// third loop writes the output. ONE BLOCK PER ROW, row-major.
//
// Why subtract the max? expf overflows float32 above about 88.7:
//
//   x = [100, 101, 102]
//   naive:         expf(100) = inf, so inf / inf = nan for every output
//   minus the max: x - 102 = [-2, -1, 0]
//                  expf    = [0.135, 0.368, 1.000]    sum = 1.503
//                  y       = [0.090, 0.245, 0.665]
//
// The answer is mathematically unchanged, because exp(x - m) = exp(x) / exp(m)
// and the exp(m) cancels between the top and the bottom. After subtracting,
// the largest exponent is 0, so expf never returns more than 1.
// ---------------------------------------------------------------------------
__global__ void softmax_kernel(const float* __restrict__ x,
                               float* __restrict__ y,
                               int rows,
                               int cols) {
    // Setup (done): point x and y at this block's row, so that below, x[c] and
    // y[c] mean "column c of my row".
    x += static_cast<size_t>(blockIdx.x) * cols;
    y += static_cast<size_t>(blockIdx.x) * cols;

    // TODO 1: each thread computes local_max, the max over ITS columns:
    //         c = threadIdx.x; c < cols; c += blockDim.x
    //   Hint: the stride is blockDim.x, not blockDim.x * gridDim.x as in
    //         vector_add_strided. How many blocks share this row?
    //   Hint: if cols < 256, some threads get no columns at all. What should
    //         local_max start at so that they don't affect the result?

    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x){
        local_max = fmaxf(local_max, x[i]);
    }
    // TODO 2: m = block_reduce<true>(local_max)
    //   Hint: every thread must make this call, even one with no columns.
    float m = block_reduce<true>(local_max);

    __syncthreads();




    // TODO 3: each thread sums expf(x[c] - m) over its columns into local_sum,
    //         then s = block_reduce<false>(local_sum)
    //   Hint: same loop as TODO 1. What should local_sum start at?
    float localSum = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x){
       localSum = localSum + expf(x[i] - m);
    }
    float s = block_reduce<false>(localSum);

    // TODO 4: each thread writes y[c] = expf(x[c] - m) / s for its columns
    //   Hint: same loop again. Why does every thread need m and s here, and
    //         not just thread 0?

    for(int i = threadIdx.x; i < cols; i += blockDim.x){
        y[i] = expf(x[i] - m) / s;
    
    }

                               }

torch::Tensor softmax(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "input must be 2D (rows, cols)");

    auto y = torch::empty_like(x);
    if (x.numel() == 0) {
        return y;  // launching 0 blocks is an error
    }
    const int rows = static_cast<int>(x.size(0));
    const int cols = static_cast<int>(x.size(1));
    const int threads = 256;  // must be a multiple of 32 (see block_reduce)

    auto stream = at::cuda::getCurrentCUDAStream();
    softmax_kernel<<<rows, threads, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax", &softmax, "softmax over the last dim of a 2D float32 CUDA tensor");
}
