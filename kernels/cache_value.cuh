#pragma once
#include <cuda_fp16.h>
__host__ __device__ inline int inkling_cache_bytes(int type) { return type == 2 ? 72 : type == 1 ? 136 : 256; }
__device__ inline float inkling_cache_value(const char *head, int col, int type) {
    if (type == 0)
        return __half2float(reinterpret_cast<const __half *>(head)[col]);
    const char *group = head + (type == 1 ? 34 : 18) * (col / 32);
    const float scale = __half2float(*reinterpret_cast<const __half *>(group));
    if (type == 1)
        return scale * reinterpret_cast<const signed char *>(group + 2)[col % 32];
    const unsigned char byte = group[2 + col % 16];
    return scale * (int(col % 32 < 16 ? byte & 15 : byte >> 4) - 8);
}
