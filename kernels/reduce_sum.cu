// Milestone 1: sum reduction, three versions.
//
//   sum_atomic   every thread atomicAdds into one float.     (done: baseline)
//   sum_shared   shared-memory tree reduction per block,
//                then one atomicAdd per block.                (TODO)
//   sum_shuffle  warp shuffles (__shfl_down_sync) inside
//                each warp, then combine warps.               (TODO)
//
// Each returns a 1-element float32 tensor. The harness skips any version
// that still throws "not implemented".
//
// Reading: PMPP ch. 10 (reduction).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

static void check_input(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
}

// ---------------------------------------------------------------------------
// v1: atomics only. Correct but slow: every thread fights over one address.
// ---------------------------------------------------------------------------
__global__ void sum_atomic_kernel(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(out, x[i]);
    }
}

torch::Tensor sum_atomic(torch::Tensor x) {
    check_input(x);
    auto out = torch::zeros({1}, x.options());
    const int n = static_cast<int>(x.numel());
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    sum_atomic_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// v2: shared-memory tree reduction. TODO.
//
// Hints:
//   - Each thread loads one (or a few, with a grid-stride loop) element(s)
//     into __shared__ float smem[blockDim.x].
//   - Halve the active threads each step: if (tid < s) smem[tid] += smem[tid + s];
//   - __syncthreads() between steps.
//   - Thread 0 atomicAdds smem[0] into *out.
// ---------------------------------------------------------------------------
__global__ void sum_shared_kernel(const float* __restrict__ x, float* out, int n) {
    __shared__ float smem[256];   // one table per block, one slot per thread

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    smem[threadIdx.x] = (i < n) ? x[i] : 0;
    __syncthreads();   

    for(int j = blockDim.x / 2; j > 0; j = j / 2){
        if (threadIdx.x < j){
            smem[threadIdx.x] = smem[threadIdx.x] + smem[threadIdx.x + j];
        }
        __syncthreads();
    }
    if (threadIdx.x < 1){
        atomicAdd(out,smem[0]);
    }

}

torch::Tensor sum_shared(torch::Tensor x) {
    check_input(x);
    auto out = torch::zeros({1}, x.options());
    const int n = static_cast<int>(x.numel());
    const int threads = 256;  // must match the size of smem in the kernel
    const int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    sum_shared_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// v3: warp shuffles. TODO.
//
// Hints:
//   - Within a warp: for (int off = 16; off > 0; off /= 2)
//         v += __shfl_down_sync(0xffffffff, v, off);
//   - Lane 0 of each warp writes its partial sum to shared memory.
//   - The first warp reduces those partials the same way.
//   - Thread 0 atomicAdds the block total into *out.
// ---------------------------------------------------------------------------
__global__ void sum_shuffle_kernel(const float* __restrict__ x, float* out, int n) {
    __shared__ float smem[8];   // one slot per warp (256 threads / 32 = 8 warps)

    // Load: each thread picks up one number.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? x[i] : 0;

    // Round 1: every warp adds up its own 32 numbers. Total ends in its first thread.
    for (int j = 16; j > 0; j = j / 2) {
        v = v + __shfl_down_sync(0xffffffff, v, j);
    }

    // The first thread of each warp writes the warp's total to shared memory.
    if (threadIdx.x % 32 == 0) {
        smem[threadIdx.x / 32] = v;
    }
    __syncthreads();   // wait until all 8 totals are written

    // Round 2: the first warp adds up the 8 totals.
    if (threadIdx.x < 32) {
        v = (threadIdx.x < 8) ? smem[threadIdx.x] : 0;
        for (int j = 4; j > 0; j = j / 2) {
            v = v + __shfl_down_sync(0xffffffff, v, j);
        }
        // Thread 0 now holds the block's total.
        if (threadIdx.x == 0) {
            atomicAdd(out, v);
        }
    }
}

torch::Tensor sum_shuffle(torch::Tensor x) {
    check_input(x);
    auto out = torch::zeros({1}, x.options());
    const int n = static_cast<int>(x.numel());
    const int threads = 256;  // must be 8 warps, to match smem in the kernel
    const int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    sum_shuffle_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sum_atomic", &sum_atomic, "sum reduction, atomics only");
    m.def("sum_shared", &sum_shared, "sum reduction, shared-memory tree");
    m.def("sum_shuffle", &sum_shuffle, "sum reduction, warp shuffles");
}
