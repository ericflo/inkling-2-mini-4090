#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
size_t verify_argmax_bytes(int rows);
void verify_argmax(const float* logits,int rows,int vocabulary,int* result,void* scratch,cudaStream_t stream);
