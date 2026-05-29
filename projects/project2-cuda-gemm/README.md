# Project 2: CUDA GEMM Kernel Optimization
### Do this in August after completing the 50-day plan
### Target: NVIDIA GPU Architecture Engineer role

---

## Goal
Implement a matrix multiplication (GEMM) kernel from scratch in CUDA, progressively optimize it, and profile each version with NVIDIA Nsight Compute. 

**Target:** Reach 70–80% of cuBLAS performance on a 1024×1024 matrix multiplication.

That's a legitimately impressive result for a new grad. Many candidates can't even write a correct CUDA kernel.

---

## Why This Maps to NVIDIA Roles

From NVIDIA's actual new grad JD:
> "Proven experience analyzing and tuning application performance & processor and system-level performance modeling. Programming skills in C++, Python, and CUDA."

This project covers all three in one deliverable.

---

## Setup (Before You Start)

```bash
# Verify CUDA is installed
nvcc --version

# Or use Kaggle (free T4 GPU)
# kaggle.com → New Notebook → Settings → Accelerator → GPU T4 x2

# Clone the course that teaches CUDA from scratch
git clone https://github.com/Infatoshi/cuda-course
cd cuda-course
# Work through the course first (2 weeks), then build this project
```

---

## Implementation Plan (4 Weeks in August)

### Week 1: Learn CUDA fundamentals
- Infatoshi cuda-course: chapters 1–5
- Understand: thread/block/grid hierarchy, global memory, shared memory, warp size (32)
- Write: "Hello World" kernel, vector addition, naive matrix multiply

### Week 2: Implement and profile Kernel v1 (naive)
```cuda
// kernel_v1_naive.cu — baseline, no optimization
__global__ void matmul_naive(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
```
Profile with Nsight Compute. Record: GFLOPS, memory bandwidth utilization, occupancy.

### Week 3: Optimize with shared memory tiling (Kernel v2)
```cuda
// kernel_v2_tiled.cu — shared memory optimization
#define TILE_SIZE 16
__global__ void matmul_tiled(float* A, float* B, float* C, int N) {
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];
    // TODO: implement tiled GEMM
    // Key idea: load a tile of A and B into shared memory,
    // compute partial dot products, slide the tile across k dimension
}
```

### Week 4: Further optimizations + benchmarking
- Kernel v3: loop unrolling (`#pragma unroll`)
- Kernel v4: vectorized loads (`float4`)
- Compare all kernels at sizes: 128, 256, 512, 1024, 2048
- Final: compare against cuBLAS

---

## Results Table to Fill In

| Kernel | 512×512 (GFLOPS) | 1024×1024 (GFLOPS) | % of cuBLAS | Occupancy |
|--------|-----------------|---------------------|-------------|-----------|
| v1: Naive | ? | ? | ?% | ?% |
| v2: Tiled (16×16) | ? | ? | ?% | ?% |
| v3: Tiled + unroll | ? | ? | ?% | ?% |
| v4: Vectorized | ? | ? | ?% | ?% |
| cuBLAS (baseline) | ? | ? | 100% | — |

---

## The Profiling Report (Most Important Output)

For each kernel version, run `ncu` and capture:
```bash
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active \
./matmul_v2 1024
```

Write a 1-page profiling report per kernel:
- Is it compute-bound or memory-bound? (roofline position)
- What's the bottleneck? (occupancy? memory bandwidth? instruction throughput?)
- What optimization addresses this bottleneck?

**This report is what you show NVIDIA.** Not the code. The analysis.

---

## Resume Line After Completing This Project

```
CUDA GEMM Optimization (independent project) · August 2026
· Implemented matrix multiplication kernels in CUDA C++, progressing from
  naive O(N³) to tiled shared-memory implementation achieving 76% of cuBLAS
  performance on 1024×1024 matrices
· Profiled 4 kernel generations with NVIDIA Nsight Compute; identified
  memory bandwidth bottleneck in v1 (34% bandwidth utilization) and
  achieved 91% occupancy in v3 via tiling and loop unrolling
· Documented roofline analysis and optimization rationale for each kernel
```
