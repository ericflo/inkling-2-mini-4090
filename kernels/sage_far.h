#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
void sage_pack_query(const float *q, int rows, int qr, int heads, int splits, __half *space, cudaStream_t stream);
void sage_pack_cache(const char *k, const char *v, __half *ks, __half *vs, int heads,
                     int keys, int splits, int kt, int vt, cudaStream_t stream);
bool sage_far_stripe(const char *k, const char *v, __half *qs, __half *ks, __half *vs, __half *out, float *lse,
                     int rows, int heads, int nkeys, int splits, int kt, int vt, float scale, cudaStream_t stream, int real_rows = 0,
                     float* accumulated = nullptr, float* near_lse = nullptr, bool cache_ready = false);
