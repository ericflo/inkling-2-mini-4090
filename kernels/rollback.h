#pragma once
#include <cuda_runtime_api.h>

struct ConvolutionRows {
    static constexpr int max_slots = 64;
    const float* source[max_slots];
    float* destination[max_slots];
    int source_pitch[max_slots];
    int destination_pitch[max_slots];
};
cudaError_t restore_convolution_rows(const ConvolutionRows& states, int slots, int channels,
                                     int history, int accepted, cudaStream_t stream);
