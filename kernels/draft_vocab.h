#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

cudaError_t copy_draft_vocabulary(void* dest, const void* source, const int32_t* ids,
                                  int rows, size_t row_bytes, cudaStream_t stream);

struct ggml_context;
struct ggml_tensor;
ggml_tensor* project_draft_rows(ggml_context* ctx, ggml_tensor* weight,
                                ggml_tensor* hidden, ggml_tensor* vocabulary_ids);
