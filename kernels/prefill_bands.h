#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

// A fixed table makes long-context runs reproducible. Each entry is the
// microbatch cap for 32,768 consecutive positions. Later positions use entry 8.
struct PrefillBands {
    std::array<int, 8> cap{};
    std::FILE* trace = nullptr;
    PrefillBands() {
        if (const char* setting = std::getenv("INKLING_PREFILL_BANDS")) {
            for (size_t i = 0; i < cap.size(); ++i) {
                char* next = nullptr;
                const long n = std::strtol(setting, &next, 10);
                if (next == setting || n < 128 || n > 65536 || n % 128 ||
                    *next != (i + 1 == cap.size() ? '\0' : ','))
                    throw std::invalid_argument("INKLING_PREFILL_BANDS needs eight comma-separated multiples of 128");
                cap[i] = int(n);
                if (*next) setting = next + 1;
            }
        }
        if (const char* path = std::getenv("INKLING_PREFILL_TIMELINE")) {
            trace = std::fopen(path, "a");
            if (!trace) throw std::runtime_error("cannot open INKLING_PREFILL_TIMELINE");
        }
    }
    ~PrefillBands() { if (trace) std::fclose(trace); }
    int limit(int64_t pos, int batch) const {
        if (!cap[0]) return batch;
        constexpr int64_t width = 32768;
        const size_t band = std::min<int64_t>(cap.size() - 1, pos / width);
        int result = std::min(batch, cap[band]);
        if (band + 1 < cap.size()) result = std::min<int64_t>(result, (band + 1) * width - pos);
        return result;
    }
    void record(size_t pos, int count, double ms) const {
        if (!trace) return;
        std::fprintf(trace, "%zu\t%d\t%.5f\n", pos, count, ms);
        std::fflush(trace);
    }
};
inline const PrefillBands& prefill_bands() {
    static const PrefillBands config;
    return config;
}
