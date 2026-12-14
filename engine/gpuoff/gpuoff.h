// gpuoff: Adreno 620 offload of batched int8 matmuls for the nord engine (verify passes, N = 1..16 tokens).
//
// Memory: everything the GPU touches lives in ION system-heap buffers imported as IO-coherent, CPU-cached memory.
// The CPU reads/writes them at normal speed and sees GPU writes without any map/unmap or cache maintenance, and the
// GPU sees CPU writes. So the engine can put its own Q8X4 matrices (and its activation / output buffers) in
// gpu_alloc() memory and the GPU reads the very same bytes ("in place"); nothing is copied per call.
// Pointers outside gpu_alloc() memory still work: weights are copied once at registration, activations/outputs are
// staged per call (a memcpy of N*K bytes / N*rows floats).
//
// Matrices use the engine's NF_Q8X4 layout unchanged (4-row groups, 32-wide blocks of 136 B: 4 x fp16 d, then 8 lane
// chunks of rows 0..3 x 4 int8). Activations are the engine's ACT_Q8 (int8 q[K], float d[K/32] per token).
//
// Typical use (rows [0,c) on the CPU pool, [c,M) on the GPU):
//     int t = gpu_gemm_async(gm, c, M, xq, xd, N, y, ldy, scale);   // returns immediately
//     ... CPU computes rows [0,c) ...
//     gpu_wait(t);                                                  // spin until the GPU rows are in y
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuMat GpuMat;

// Load libOpenCL, build kernels, create the queue. driver_cpu >= 0 starts a submit thread pinned there (it does the
// enqueue/flush/copy work so the caller only posts a job); -1 submits from the calling thread. Returns 0 if usable.
int   gpu_init(int driver_cpu);
void  gpu_shutdown(void);

// IO-coherent, CPU-cached memory shared with the GPU (64 B aligned). Never freed before gpu_shutdown().
void *gpu_alloc(size_t bytes);
int   gpu_owns(const void *p);   // 1 if p lies inside gpu_alloc() memory

// Register an NF_Q8X4 matrix (M rows, K columns, stride = bytes per 4-row group = K/32*136). Only rows >= gpu_row0 can
// later be sent to the GPU (they get a small side table: int16 sums of each 32-block, 8 B per 136 B block).
// If data lies in gpu_alloc() memory it is used in place, otherwise rows [gpu_row0, M) are copied once.
GpuMat *gpu_mat_q8x4(const uint8_t *data, int M, int K, size_t stride, int gpu_row0);
// Same for either X4 format: GPU_Q8X4 (stride K/32*136) or GPU_Q4X4 (the engine's NF_Q4X4 from Q4_0, stride K/32*72).
// | GPU_REPACK: keep a GPU-only c-major int8 copy of the GPU rows instead (coalesced; Q4 rows become 8-bit there).
enum { GPU_Q8X4 = 1, GPU_Q4X4 = 2, GPU_REPACK = 0x100 };
GpuMat *gpu_mat_x4(int fmt, const uint8_t *data, int M, int K, size_t stride, int gpu_row0);

// y[n*ldy + r] = scale * dot(row r, x_n) for r in [r0, r1) (multiples of 4) and n < N (N <= 16).
// xq[n]: int8[K] (16 B aligned), xd[n]: float[K/32]. Returns a ticket for gpu_wait. Inputs must stay unchanged and
// y untouched until gpu_wait returns. At most 8 jobs in flight.
int   gpu_gemm_async(GpuMat *m, int r0, int r1, const int8_t *const *xq, const float *const *xd, int N,
                     float *y, int ldy, float scale);
// Same over nrep row ranges [r0 + i*rstride, r1 + i*rstride) in one launch (e.g. one 64-wide slice of all 4
// hyper-connection streams of hc_up: r0 = i0, r1 = i0 + w, nrep = 4, rstride = n_embd).
int   gpu_gemm_async_rep(GpuMat *m, int r0, int r1, int nrep, int rstride, const int8_t *const *xq, const float *const *xd,
                         int N, float *y, int ldy, float scale);
void  gpu_wait(int ticket);      // spins (no sleep); copies staged outputs into y

// Timing helpers for tuning: GPU rows/second the last jobs achieved, and launch overhead stats.
typedef struct { double jobs, submit_us, wait_us, gpu_rows, kernel_us; } GpuStats;
void  gpu_stats(GpuStats *s, int reset);

// Kernel choice (exposed for benchmarks): nt = tokens per work-item (1,2,4,8,16); sk = split-K lanes per 4-row group
// (0 = one work-item walks the whole row; 2..128 = lanes share K and reduce in local memory). 0 = automatic.
void  gpu_force_kernel(int nt, int sk);

#ifdef __cplusplus
}
#endif
