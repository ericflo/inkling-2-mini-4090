#pragma once
#include <cuda_runtime.h>

cudaError_t inkling_draft_inputs(const void* row, const float* weights, const float* taps,
    float4 alpha, int embd, int rows, int position, int local, int global,
    int local_cells, int global_cells, float eps, float* x, float* recurrent,
    int* positions, int* local_indices, int* global_indices, cudaStream_t stream);
