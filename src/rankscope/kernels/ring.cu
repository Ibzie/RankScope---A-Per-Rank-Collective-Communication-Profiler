// ring.cu -- hand-written ring all-reduce on one GPU.
//
// N logical ranks are slices of one allocation. There is no network: the point
// is the data movement pattern and what it costs.
//
// Buffer layout, buf[r, c, i], shape [N, N, C]:
//   r  which logical rank holds this copy
//   c  which chunk of the all-reduce (the buffer is split N ways)
//   i  element within the chunk
//
// Ring schedule, step k = 0 .. N-2:
//   reduce-scatter: rank r sends chunk (r-k) mod N to rank r+1 and
//                   accumulates chunk (r-k-1) mod N received from rank r-1
//   all-gather:     rank r sends chunk (r+1-k) mod N to rank r+1 and
//                   receives chunk (r-k) mod N from rank r-1
//
// The last chunk a rank reduces and the first it fans out are the same one:
// after the reduce-scatter, rank r owns chunk (r+1) mod N.
//
// Three ways of running the same thing are here:
//   * one hop per launch   (reduce_scatter_hop / all_gather_hop) -- the driver
//     in labs/02_ring_allreduce.py loops the schedule in Python
//   * ring_allreduce_coop  -- the whole schedule fused into one persistent
//     cooperative launch, blocks = logical ranks, grid.sync() = the network
//   * direct_allreduce     -- one kernel that reads all N copies and writes
//     the sum back to each; the "what if there were no ring" baseline

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>

namespace cg = cooperative_groups;

static void check(cudaError_t err, const char* what) {
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err));
}

// Enough blocks to cover n elements with 256 threads each, capped.
static int grid_for(long long n, int threads = 256) {
    long long blocks = (n + threads - 1) / threads;
    blocks = std::max<long long>(1, std::min<long long>(blocks, 65535));
    return static_cast<int>(blocks);
}

// ---------------------------------------------------------------------------
// one hop
// ---------------------------------------------------------------------------

// dst += src   (the receive side of a reduce-scatter step)
__global__ void add_chunk_kernel(float* __restrict__ dst,
                                 const float* __restrict__ src,
                                 long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        dst[i] += src[i];
    }
}

// dst = src    (the receive side of an all-gather step)
__global__ void copy_chunk_kernel(float* __restrict__ dst,
                                  const float* __restrict__ src,
                                  long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

void ring_reduce_scatter_hop(torch::Tensor dst, torch::Tensor src) {
    TORCH_CHECK(dst.is_cuda() && src.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(),
                "hop operands must be contiguous");
    TORCH_CHECK(dst.numel() == src.numel(), "dst and src must have equal size");
    long long n = dst.numel();
    int threads = 256;
    add_chunk_kernel<<<grid_for(n, threads), threads>>>(
        dst.data_ptr<float>(), src.data_ptr<float>(), n);
    check(cudaGetLastError(), "ring_reduce_scatter_hop");
}

void ring_all_gather_hop(torch::Tensor dst, torch::Tensor src) {
    TORCH_CHECK(dst.is_cuda() && src.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(),
                "hop operands must be contiguous");
    TORCH_CHECK(dst.numel() == src.numel(), "dst and src must have equal size");
    long long n = dst.numel();
    int threads = 256;
    copy_chunk_kernel<<<grid_for(n, threads), threads>>>(
        dst.data_ptr<float>(), src.data_ptr<float>(), n);
    check(cudaGetLastError(), "ring_all_gather_hop");
}

// ---------------------------------------------------------------------------
// direct fused all-reduce (one launch, no ring)
// ---------------------------------------------------------------------------

// For every element: sum the N copies, write the sum back to all N.
__global__ void direct_allreduce_kernel(float* __restrict__ buf,
                                        int n_ranks,
                                        long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < n_ranks; ++r) {
            sum += buf[(long long)r * n + i];
        }
        for (int r = 0; r < n_ranks; ++r) {
            buf[(long long)r * n + i] = sum;
        }
    }
}

void direct_allreduce(torch::Tensor buf) {
    TORCH_CHECK(buf.is_cuda() && buf.is_contiguous(), "buf must be contiguous CUDA");
    TORCH_CHECK(buf.dim() >= 2 && buf.size(0) == buf.size(1),
                "buf must be [N, N, C]");
    int n_ranks = static_cast<int>(buf.size(0));
    long long n = buf.numel() / n_ranks;   // elements per rank (N chunks)
    int threads = 256;
    direct_allreduce_kernel<<<grid_for(n, threads), threads>>>(
        buf.data_ptr<float>(), n_ranks, n);
    check(cudaGetLastError(), "direct_allreduce");
}

// ---------------------------------------------------------------------------
// persistent cooperative version of the ring
// ---------------------------------------------------------------------------

// The whole all-reduce in one launch. Block x serves logical rank
// x / slices and the sub-slice x % slices of that rank's chunk. grid.sync() is
// the "wait for the other ranks" that a real ring would get from the network.
__global__ void ring_coop_kernel(float* __restrict__ buf,
                                 int n_ranks,
                                 long long chunk,
                                 int slices) {
    cg::grid_group grid = cg::this_grid();

    const int r = blockIdx.x / slices;
    const int s = blockIdx.x % slices;
    const int prev = (r + n_ranks - 1) % n_ranks;

    const long long step = (long long)blockDim.x * slices;
    const long long base = (long long)s * blockDim.x + threadIdx.x;

    // reduce-scatter
    for (int k = 0; k < n_ranks - 1; ++k) {
        const int j = ((r - k - 1) % n_ranks + n_ranks) % n_ranks;
        float* dst = buf + ((long long)r * n_ranks + j) * chunk;
        const float* src = buf + ((long long)prev * n_ranks + j) * chunk;
        for (long long i = base; i < chunk; i += step) dst[i] += src[i];
        grid.sync();
    }

    // all-gather
    for (int k = 0; k < n_ranks - 1; ++k) {
        const int j = ((r - k) % n_ranks + n_ranks) % n_ranks;
        float* dst = buf + ((long long)r * n_ranks + j) * chunk;
        const float* src = buf + ((long long)prev * n_ranks + j) * chunk;
        for (long long i = base; i < chunk; i += step) dst[i] = src[i];
        grid.sync();
    }
}

static int coop_max_blocks(int threads) {
    int per_sm = 0;
    cudaError_t err =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ring_coop_kernel, threads, 0);
    if (err != cudaSuccess) return 0;
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    return per_sm * sm_count;
}

// How many slices per rank will fit a cooperative launch on this GPU.
int ring_coop_max_slices(int n_ranks, int threads) {
    int total = coop_max_blocks(threads);
    if (n_ranks <= 0) return 0;
    return total / n_ranks;
}

void ring_allreduce_coop(torch::Tensor buf, int slices) {
    TORCH_CHECK(buf.is_cuda() && buf.is_contiguous(), "buf must be contiguous CUDA");
    TORCH_CHECK(buf.dim() == 3 && buf.size(0) == buf.size(1), "buf must be [N, N, C]");
    TORCH_CHECK(slices >= 1, "slices must be >= 1");

    int n_ranks = static_cast<int>(buf.size(0));
    long long chunk = buf.size(2);
    int threads = 256;
    int blocks = n_ranks * slices;

    float* p = buf.data_ptr<float>();
    void* args[] = {&p, &n_ranks, &chunk, &slices};

    cudaError_t err = cudaLaunchCooperativeKernel(
        (const void*)ring_coop_kernel, dim3(blocks), dim3(threads), args, 0, nullptr);
    check(err, "ring_allreduce_coop");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_scatter_hop", &ring_reduce_scatter_hop,
          "dst += src for one chunk (one reduce-scatter hop)");
    m.def("all_gather_hop", &ring_all_gather_hop,
          "dst = src for one chunk (one all-gather hop)");
    m.def("direct_allreduce", &direct_allreduce,
          "single-kernel all-reduce over a [N, N, C] buffer");
    m.def("ring_allreduce_coop", &ring_allreduce_coop,
          "fused ring all-reduce in one cooperative launch");
    m.def("ring_coop_max_slices", &ring_coop_max_slices,
          "max slices per rank that fit a cooperative launch");
}
