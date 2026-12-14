// Milestone 3: matrix multiply, versions 1 to 3.
//
//   C = A x B        A is M x K,  B is K x N,  C is M x N
//   C[row][col] = sum over k of A[row][k] * B[k][col]
//
//   v1  naive:      a warp walks down a column (the slow way, on purpose)
//   v2  coalesced:  same math, but a warp walks along a row
//   v3  tiled:      copy 32x32 tiles into shared memory, then multiply there
//
// The host wrappers are done; the three kernel bodies are TODO.
//
// Everything is row-major and stored flat: A, B and C are plain float*, so you
// can't write A[row][k] in code. Work out the flat index for each one.
//
// Walkthrough: days/day-matmul-v1-v3.md
// Reading: PMPP ch. 5 (memory bandwidth, coalescing, tiling).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Every version uses TILE x TILE = 1024 threads per block, and each block
// computes one TILE x TILE square of C. One thread computes one element of C.
//
// With a 2D block, a warp is 32 threads with consecutive threadIdx.x and the
// SAME threadIdx.y. That fact is the whole difference between v1 and v2.
constexpr int TILE = 32;

static void check_inputs(const torch::Tensor& A, const torch::Tensor& B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32 && B.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "inputs must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match: A is (M, K), B is (K, N)");
}

// How many blocks it takes to cover n elements, rounding up.
static int tiles_for(int n) {
    return (n + TILE - 1) / TILE;
}

// ---------------------------------------------------------------------------
// v1: naive. threadIdx.x picks the ROW. This is deliberately the bad mapping.
//
// The 32 threads of a warp have 32 different rows and one shared col. At each
// step of the k loop, the warp touches:
//
//   A[row][k]    32 different rows, K floats apart   -> SCATTERED (uncoalesced)
//   B[k][col]    the same element for all 32 threads -> one small read
//
// and at the end, C[row][col] is scattered too. Memory is fetched in 32-byte
// pieces (8 floats), so each scattered read of A fetches 8 floats to use 1.
// ---------------------------------------------------------------------------
__global__ void matmul_v1_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    // TODO 1: work out which element of C this thread owns.
    //   Hint: it's the index line from vector_add, done once per direction.

    // TODO 2: some threads may own nothing. When does that happen?

    // TODO 3: compute your element of C.
    //   Hint: where should the running total live?

    // TODO 4: store the result.
}

// ---------------------------------------------------------------------------
// v2: coalesced. Same math and same loop, but threadIdx.x picks the COLUMN.
//
// Now the 32 threads of a warp have one shared row and 32 consecutive cols:
//
//   A[row][k]    the same element for all 32 threads -> one small read
//   B[k][col]    32 consecutive floats               -> COALESCED
//   C[row][col]  32 consecutive floats               -> COALESCED
//
// Every fetched float gets used by the warp that asked for it.
// ---------------------------------------------------------------------------
__global__ void matmul_v2_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    // Find my spot in C: x counts across, y counts down.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) {
        return;
    }

    // Row `row` of A times column `col` of B.
    float total = 0.0f;
    for (int k = 0; k < K; k++) {
        total += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = total;
}

// ---------------------------------------------------------------------------
// v3: shared-memory tiling. Same thread mapping as v2.
//
// In v2, the 32 threads along a row of the block each read the same A[row][k],
// and the 32 threads down a column each read the same B[k][col]. In v3 the
// block loads each value from global memory ONCE, puts it in shared memory, and
// all 32 threads that need it read it from there.
//
// Whole rows of A don't fit in shared memory, so the block works through K in
// chunks of TILE, with one tile of A and one of B at a time. A tile has 1024
// slots and the block has 1024 threads, so each thread loads one slot of each.
//
// The picture is in section 4 of the walkthrough.
// ---------------------------------------------------------------------------
__global__ void matmul_v3_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    float total = 0.0f;

    for(int i = 0; i < K; i += TILE){
        As[threadIdx.y][threadIdx.x] = 0.0f;
        Bs[threadIdx.y][threadIdx.x] = 0.0f;

        if (row < M && i + threadIdx.x < K){
            As[threadIdx.y][threadIdx.x] = A[row * K + i + threadIdx.x];
        }
        if (col < N && i + threadIdx.y < K){
            Bs[threadIdx.y][threadIdx.x] = B[(i + threadIdx.y) * N + col];
        }

        __syncthreads();

        for(int j = 0; j < TILE; j++){
            total += Bs[j][threadIdx.x] * As[threadIdx.y][j];
        }
        __syncthreads();
    }

    if (row < M && col < N){
        C[row * N + col] = total;
    }
}

// ---------------------------------------------------------------------------
// Host wrappers (done).
// ---------------------------------------------------------------------------
torch::Tensor matmul_v1(torch::Tensor A, torch::Tensor B) {
    check_inputs(A, B);
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    auto C = torch::empty({M, N}, A.options());
    if (C.numel() == 0) {
        return C;  // launching 0 blocks is an error
    }
    const dim3 grid(tiles_for(M), tiles_for(N));  // x covers ROWS here
    const dim3 block(TILE, TILE);
    auto stream = at::cuda::getCurrentCUDAStream();
    matmul_v1_kernel<<<grid, block, 0, stream>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_v2(torch::Tensor A, torch::Tensor B) {
    check_inputs(A, B);
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    auto C = torch::empty({M, N}, A.options());
    if (C.numel() == 0) {
        return C;
    }
    const dim3 grid(tiles_for(N), tiles_for(M));  // x covers COLUMNS
    const dim3 block(TILE, TILE);
    auto stream = at::cuda::getCurrentCUDAStream();
    matmul_v2_kernel<<<grid, block, 0, stream>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_v3(torch::Tensor A, torch::Tensor B) {
    check_inputs(A, B);
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    auto C = torch::empty({M, N}, A.options());
    if (C.numel() == 0) {
        return C;
    }
    const dim3 grid(tiles_for(N), tiles_for(M));  // x covers COLUMNS
    const dim3 block(TILE, TILE);
    auto stream = at::cuda::getCurrentCUDAStream();
    matmul_v3_kernel<<<grid, block, 0, stream>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul_v1", &matmul_v1, "C = A x B, naive (threadIdx.x is the row)",
          pybind11::arg("A"), pybind11::arg("B"));
    m.def("matmul_v2", &matmul_v2, "C = A x B, coalesced (threadIdx.x is the column)",
          pybind11::arg("A"), pybind11::arg("B"));
    m.def("matmul_v3", &matmul_v3, "C = A x B, 32x32 shared-memory tiles",
          pybind11::arg("A"), pybind11::arg("B"));
}
