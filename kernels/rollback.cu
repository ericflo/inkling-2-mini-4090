#include "rollback.h"

namespace {
template<int History>
__global__ void restore_rows(ConvolutionRows states, int channels, int width, int accepted) {
    const int slot = blockIdx.y;
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    const int history = History ? History : width;
    if (element >= channels * history) return;
    const int channel = element / history;
    const int column = element % history;
    states.destination[slot][channel * states.destination_pitch[slot] + column] =
        states.source[slot][channel * states.source_pitch[slot] + accepted + column];
}
}
cudaError_t restore_convolution_rows(const ConvolutionRows& states, int slots, int channels,
                                     int history, int accepted, cudaStream_t stream) {
    dim3 grid((channels * history + 255) / 256, slots);
    if (history == 3) restore_rows<3><<<grid,256,0,stream>>>(states,channels,history,accepted);
    else restore_rows<0><<<grid,256,0,stream>>>(states,channels,history,accepted);
    return cudaGetLastError();
}
