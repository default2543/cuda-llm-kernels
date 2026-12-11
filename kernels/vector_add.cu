// Milestone 1: vector add. A complete, working example of the pattern every
// kernel in this repo follows:
//   1. a __global__ kernel
//   2. a host wrapper that checks inputs, allocates the output, launches
//   3. a PYBIND11 binding so Python (and the harness) can call it
//
// Copy this file as the template for each new kernel.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

static void check_inputs(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.numel() == b.numel(), "size mismatch");
}

// ---------------------------------------------------------------------------
// One thread per element (same as Day 1), block size now chosen by the caller.
// ---------------------------------------------------------------------------
__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b, int64_t threads) {
    check_inputs(a, b);
    TORCH_CHECK(threads >= 1 && threads <= 1024, "threads must be 1..1024");
    auto c = torch::empty_like(a);
    const int n = static_cast<int>(a.numel());
    const int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    vector_add_kernel<<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

// ---------------------------------------------------------------------------
// Grid-stride loop: a FIXED number of blocks; each thread handles several
// elements, jumping ahead by the total number of threads each time.
//
// Example: 2 blocks x 4 threads = 8 threads, n = 20
//   thread 0 does i = 0, 8, 16
//   thread 1 does i = 1, 9, 17
//   ...
//   thread 7 does i = 7, 15        (23 would be past the end)
// ---------------------------------------------------------------------------
__global__ void vector_add_strided_kernel(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          float* __restrict__ c,
                                          int n) {
   
                                            
    int start = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = start; i < n; i += (blockDim.x * gridDim.x)){
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vector_add_strided(torch::Tensor a, torch::Tensor b,
                                 int64_t blocks, int64_t threads) {
    check_inputs(a, b);
    TORCH_CHECK(threads >= 1 && threads <= 1024, "threads must be 1..1024");
    TORCH_CHECK(blocks >= 1, "blocks must be >= 1");
    auto c = torch::empty_like(a);
    const int n = static_cast<int>(a.numel());
    auto stream = at::cuda::getCurrentCUDAStream();
    vector_add_strided_kernel<<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add", &vector_add, "c = a + b, one thread per element",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("threads") = 256);
    m.def("vector_add_strided", &vector_add_strided, "c = a + b, grid-stride loop",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("blocks"), pybind11::arg("threads") = 256);
}