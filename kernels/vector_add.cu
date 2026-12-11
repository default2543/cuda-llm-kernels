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

__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32,
                "float32 only");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.numel() == b.numel(), "size mismatch");

    auto c = torch::empty_like(a);
    const int n = static_cast<int>(a.numel());
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    auto stream = at::cuda::getCurrentCUDAStream();
    vector_add_kernel<<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add", &vector_add, "c = a + b (CUDA, float32)");
}
