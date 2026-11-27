#pragma once
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct ggml_tensor;
class KvPrecisionTrial {
public:
    virtual ~KvPrecisionTrial() = default;
    virtual void seal_before(int64_t position) = 0;
};
std::shared_ptr<KvPrecisionTrial> make_kv_precision_trial(
    const char* path, int recent,
    const std::vector<std::pair<ggml_tensor*, ggml_tensor*>>& slots);
