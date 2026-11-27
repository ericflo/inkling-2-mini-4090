// Build a GGUF from the two published checkpoints, with bounded host memory.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

struct Source {
    ggml_context *tensors = nullptr;
    gguf_context *metadata;
    File file;
    explicit Source(const char *path)
        : metadata(gguf_init_from_file(path, {true, &tensors})), file(std::fopen(path, "rb"), std::fclose) {
        if (!metadata || !file)
            throw std::runtime_error("cannot open " + std::string(path));
    }
    ~Source() {
        gguf_free(metadata);
        ggml_free(tensors);
    }
};

void transfer(FILE *src, FILE *dst, size_t size) {
    static std::vector<unsigned char> buf(8 << 20);
    while (size) {
        const size_t n = std::min(size, buf.size());
        if (std::fread(buf.data(), 1, n, src) != n || std::fwrite(buf.data(), 1, n, dst) != n)
            throw std::runtime_error("short tensor transfer");
        size -= n;
    }
}

void quantize_bf16(FILE *src, FILE *dst, const ggml_tensor *tensor, ggml_type target_type) {
    const int64_t width = tensor->ne[0], rows = ggml_nrows(tensor), batch = 256;
    const size_t stride = ggml_row_size(target_type, width);
    std::vector<ggml_bf16_t> bf16(batch * width);
    std::vector<float> values(bf16.size());
    std::vector<uint8_t> quantized(batch * stride);
    for (int64_t start = 0; start < rows; start += batch) {
        const int64_t n = std::min(batch, rows - start);
        if (std::fread(bf16.data(), sizeof(ggml_bf16_t), n * width, src) != size_t(n * width))
            throw std::runtime_error("short BF16 expert tensor");
        ggml_bf16_to_fp32_row(bf16.data(), values.data(), n * width);
        const size_t bytes =
            ggml_quantize_chunk(target_type, values.data(), quantized.data(), 0, n, width, nullptr);
        if (bytes != n * stride || std::fwrite(quantized.data(), 1, bytes, dst) != bytes)
            throw std::runtime_error("failed writing quantized tensor");
    }
}

int main(int argc, char **argv) try {
    if (argc != 5 || (std::string(argv[1]) != "q8-experts" && std::string(argv[1]) != "restored" &&
                      std::string(argv[1]) != "draft-q8" && std::string(argv[1]) != "draft-q4" && std::string(argv[1]) != "draft-q5")) {
        std::fprintf(stderr, "usage: mixed_weights q8-experts|restored|draft-q8|draft-q4|draft-q5 XL.gguf full.gguf output.gguf\n");
        return 2;
    }
    Source xl(argv[2]), full(argv[3]);
    const std::string mode = argv[1];
    const bool draft = mode.rfind("draft-", 0) == 0;
    const ggml_type target_type = mode == "draft-q4" ? GGML_TYPE_Q4_K :
                                  mode == "draft-q5" ? GGML_TYPE_Q5_K : GGML_TYPE_Q8_0;
    const bool restore_shared = std::string(argv[1]) == "restored";
    auto out = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_empty(), gguf_free);
    gguf_set_kv(out.get(), xl.metadata);
    struct Entry {
        Source *source;
        const ggml_tensor *tensor;
        int64_t source_index;
        bool quantize;
    };
    std::vector<Entry> entries;
    for (int64_t i = 0; i < gguf_get_n_tensors(xl.metadata); ++i) {
        const std::string name = gguf_get_tensor_name(xl.metadata, i);
        auto *small = ggml_get_tensor(xl.tensors, name.c_str());
        auto *original = ggml_get_tensor(full.tensors, name.c_str());
        if (!original || !ggml_are_same_shape(small, original))
            throw std::runtime_error("incompatible tensor " + name);
        const bool gate = small->type == GGML_TYPE_Q6_K && original->type == GGML_TYPE_BF16 &&
                          name.find("ffn_gate_up_exps.weight") != std::string::npos;
        const bool quantize = gate || (draft && original->type == GGML_TYPE_BF16 && original->ne[1] > 1 &&
                                       original->ne[0] % ggml_blck_size(target_type) == 0);
        const bool shared =
            restore_shared && small->type != original->type && name.find("_exps.") == std::string::npos;
        Source *src = quantize || shared ? &full : &xl;
        const auto *t = quantize || shared ? original : small;
        gguf_add_tensor(out.get(), t);
        if (quantize)
            gguf_set_tensor_type(out.get(), name.c_str(), target_type);
        entries.push_back({src, t, gguf_find_tensor(src->metadata, name.c_str()), quantize});
    }
    const fs::path final = argv[4], tmp = final.string() + ".tmp." + std::to_string(getpid());
    if (fs::exists(final))
        throw std::runtime_error("output already exists");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{tmp};
    if (!gguf_write_to_file(out.get(), tmp.c_str(), true))
        throw std::runtime_error("cannot create output GGUF");
    File dst(std::fopen(tmp.c_str(), "r+b"), std::fclose);
    if (!dst)
        throw std::runtime_error("cannot reopen output GGUF");
    const size_t meta = gguf_get_meta_size(out.get());
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto &e = entries[i];
        if (fseeko(e.source->file.get(),
                   gguf_get_data_offset(e.source->metadata) +
                       gguf_get_tensor_offset(e.source->metadata, e.source_index),
                   SEEK_SET) ||
            fseeko(dst.get(), meta + gguf_get_tensor_offset(out.get(), i), SEEK_SET))
            throw std::runtime_error("tensor seek failed");
        if (e.quantize)
            quantize_bf16(e.source->file.get(), dst.get(), e.tensor, target_type);
        else
            transfer(e.source->file.get(), dst.get(), ggml_nbytes(e.tensor));
    }
    const size_t alignment = gguf_get_alignment(out.get());
    const auto end = ftello(dst.get());
    if (end < 0 || std::fflush(dst.get()) ||
        ftruncate(fileno(dst.get()), (end + alignment - 1) / alignment * alignment))
        throw std::runtime_error("incomplete output");
    dst.reset();
    fs::create_hard_link(tmp, final);
    std::printf("Wrote %s (%ju bytes)\n", final.c_str(), (uintmax_t)fs::file_size(final));
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
