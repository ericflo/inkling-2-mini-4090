#pragma once

// Sum the eight routed expert rows in the ordering used by k_moe_wsum.
// The route IDs may be a strided view when the router keeps the entire sort.
__device__ __forceinline__ float prompt_expert_sum(const float* expert, const float* route,
        const float* expert_scale, const int* ids, long id_stride, int channels, int token, int channel) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t row = size_t(token) * 8 + k;
        const float weight = expert_scale ? __fmul_rn(route[row], expert_scale[ids[size_t(token) * id_stride + k]])
                                          : route[row];
        sum = fmaf(expert[row * channels + channel], weight, sum);
    }
    return sum;
}

template<int Rows, int Columns>
__global__ void prompt_expert_convolution(const float* __restrict__ expert, const float* __restrict__ route,
        const float* __restrict__ weight, const float* __restrict__ state, const float* __restrict__ residual,
        const float* __restrict__ expert_scale, const int* __restrict__ ids, long id_stride,
        float* __restrict__ output, int channels, int count, float scale) {
    __shared__ float tile[Rows + 3][Columns];
    const int first = blockIdx.y * Rows;
    for (int i = threadIdx.x; i < (Rows + 3) * Columns; i += blockDim.x) {
        const int local = i % Columns;
        const int channel = blockIdx.x * Columns + local;
        const int token = first + i / Columns - 3;
        if (token < 0) tile[i / Columns][local] = state[channel * 3 + token + 3];
        else if (token < count) tile[i / Columns][local] = prompt_expert_sum(
                expert, route, expert_scale, ids, id_stride, channels, token, channel);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Rows * Columns; i += blockDim.x) {
        const int r = i / Columns, c = i % Columns;
        const int channel = blockIdx.x * Columns + c, token = first + r;
        if (token >= count) continue;
        float conv = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) conv = fmaf(tile[r + j][c], weight[channel * 4 + j], conv);
        const size_t address = size_t(token) * channels + channel;
        const float update = __fmul_rn(scale, __fadd_rn(tile[r + 3][c], conv));
        output[address] = __fadd_rn(residual[address], update);
    }
}

// A separate launch keeps the old convolution state visible to every time tile.
__global__ void prompt_expert_tail(const float* expert, const float* route, const float* expert_scale,
        const int* ids, long id_stride, float* state, int channels, int count) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int j = blockIdx.y;
    state[channel * 3 + j] = prompt_expert_sum(expert, route, expert_scale, ids, id_stride,
                                               channels, count - 3 + j, channel);
}
