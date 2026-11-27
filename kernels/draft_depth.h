#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

// Expected accepted-prefix length divided by measured full-step latency.
// A distribution fitted outside the test workload supplies one two-parameter
// probability calibration per proposal position. Target verification is unchanged.
struct DraftDepth {
    bool enabled = false;
    bool explore = false;
    std::FILE* trace = nullptr;
    double cost[8] = {}, intercept[8] = {}, slope[8] = {};

    DraftDepth() {
        if (const char* name = std::getenv("INKLING_DRAFT_DEPTH_MODEL")) {
            std::ifstream file(name);
            int version = 0;
            if (!(file >> version) || version != 1) throw std::runtime_error("invalid draft depth calibration");
            for (int i=0; i<7; ++i) {
                if (!(file >> cost[i] >> intercept[i] >> slope[i]) || !(cost[i]>0) ||
                        !std::isfinite(cost[i]) || !std::isfinite(intercept[i]) || !std::isfinite(slope[i]))
                    throw std::runtime_error("invalid draft depth coefficients");
            }
            enabled = true;
        }
        if (const char* path = std::getenv("INKLING_DRAFT_DEPTH_TRACE")) {
            trace = std::fopen(path, "a");
            if (!trace) throw std::runtime_error("could not open draft depth trace");
        }
        if (const char* mode = std::getenv("INKLING_DRAFT_DEPTH_EXPLORE")) explore = std::atoi(mode)>0;
    }
    ~DraftDepth() { if (trace) std::fclose(trace); }
    int select(int base, int available, int64_t pos, const float* prob) const {
        available = std::min(7,available);
        if (available < 2) return base;
        if (explore) {
            // A position hash assigns three quarters of steps all available labels.
            uint32_t h = (uint32_t)pos;
            h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
            return (h & 3) ? available : 1 + ((h >> 2) % available);
        }
        if (!enabled) return base;
        double score = 1.0/cost[0], expected = 1, survival = 1;
        int best = 1;
        for (int i=1; i<available; ++i) {
            const double p=std::clamp(double(prob[i]),1e-5,1.-1e-5);
            survival /= 1.+std::exp(-std::clamp(intercept[i]+slope[i]*std::log(p/(1.-p)),-30.,30.));
            expected += survival;
            if (expected/cost[i] > score) { best=i+1; score=expected/cost[i]; }
        }
        return best;
    }
    void record(int64_t pos,int proposed,int verified,int committed,double draft_ms,
                double verify_ms,double post_ms,const float* prob) const {
        if (!trace) return;
        std::fprintf(trace,"%lld %d %d %d %.5f %.5f %.5f",(long long)pos,proposed,verified,committed,draft_ms,verify_ms,post_ms);
        for (int i=0;i<proposed;++i) std::fprintf(trace," %.8g",prob[i]);
        std::fputc('\n',trace);
        std::fflush(trace);
    }
};
