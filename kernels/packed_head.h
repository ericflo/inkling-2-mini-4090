#pragma once

#include <memory>

struct ggml_context;
struct ggml_tensor;
struct PackedHead;

// The host tensor contains the original contiguous BF16 weights for the CPU fallback.
std::shared_ptr<PackedHead> pack_output_weights(ggml_tensor* host_weight, int mode);
ggml_tensor* packed_output(ggml_context* ctx, PackedHead* head, ggml_tensor* hidden, bool target);
ggml_tensor* packed_weight_rows(ggml_context* ctx, PackedHead* head, ggml_tensor* gpu_dependency, int first, int count);
