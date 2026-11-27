#pragma once
#include <cuda_runtime.h>
// Older keys have zero learned relative bias. Evaluate those tiles separately and
// merge their softmax mass into the output of the recent-key attention kernel.
struct FarWorkspace {
    void *storage;
    float *near_lse;
    int stripe;
    void *spare = nullptr;
};
size_t release_far_attention();
bool prepare_far_attention(int rows, int heads, int kv_heads, FarWorkspace *work, cudaStream_t stream);
void add_far_attention(const FarWorkspace &work, const float *q, const char *k, const char *v, int rows, int heads,
                       int kv_heads, int far_keys, int kt, int vt, float scale, float *out, cudaStream_t stream);
