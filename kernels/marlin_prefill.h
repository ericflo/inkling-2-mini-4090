#pragma once
#include <memory>
#include <string>
struct ggml_context;
struct ggml_tensor;
struct MarlinLayer;
std::shared_ptr<MarlinLayer> load_marlin_layer(const std::string& model, float beta, float limit);
ggml_tensor* marlin_prefill(ggml_context*, MarlinLayer*, ggml_tensor* input, ggml_tensor* ids, ggml_tensor* weights);
