#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct ggml_tensor;
struct VirtualKvCache {
    virtual ~VirtualKvCache() = default;
    virtual void ensure(int64_t rows) = 0;
    virtual void discard_suffix(int64_t retained_rows) = 0;
    virtual size_t reserved_bytes() const = 0;
};
std::shared_ptr<VirtualKvCache> reserve_virtual_kv(const std::vector<ggml_tensor*>& tensors, int row_step);
