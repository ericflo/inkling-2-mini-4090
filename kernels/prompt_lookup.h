#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Draft a continuation seen in the current request. Verify every proposal with
// the target before exposing it. One four-token hash table costs 4 MiB at 1M.
class PromptLookup {
  public:
    explicit PromptLookup(size_t tokens) {
        size_t slots = 4096;
        while (slots < tokens && slots < (1u << 20))
            slots *= 2;
        last.assign(slots, -1);
        if (tokens && std::getenv("INKLING_LOOKUP_MULTIPLE"))
            previous.resize(slots, {-1, -1});
    }
    int propose(const std::vector<int32_t> &fed, int32_t next, int32_t *draft, int cap) {
        update(fed);
        const int n = static_cast<int>(fed.size());
        draft[0] = next;
        if (n < 3 || cap < 2)
            return 1;
        const auto key = hash(fed[n - 3], fed[n - 2], fed[n - 1], next);
        int at = last[key];
        if (!previous.empty()) {
            int best = 0;
            for (const int candidate : {at, previous[key][0], previous[key][1]}) {
                if (candidate < 3 || candidate + 1 >= n || fed[candidate] != next)
                    continue;
                int match = 1;
                const int limit = std::min({32, n, candidate}) + 1;
                while (match < limit && fed[candidate - match] == fed[n - match])
                    ++match;
                if (match > best) {
                    best = match;
                    at = candidate;
                }
            }
            if (best < 4)
                return 1;
            if (best < 8)
                cap = std::min(cap, best - 1);
        }
        if (at < 3 || fed[at] != next || fed[at - 1] != fed[n - 1] || fed[at - 2] != fed[n - 2] ||
            fed[at - 3] != fed[n - 3])
            return 1;
        const int count = std::min(cap, n - at);
        std::copy_n(fed.data() + at + 1, count - 1, draft + 1);
        return count;
    }

    // Probe a virtual prefix made of committed history followed by the neural draft.
    // Only committed tokens enter the hash table, so a rejected draft cannot pollute later probes.
    int extend(const std::vector<int32_t>& fed,int32_t* draft,int count,int cap,int threshold) {
        if(count<1 || count>=cap)return count;
        update(fed);
        const int size=fed.size(), end=size+count;
        if(end<threshold)return count;
        auto at=[&](int i){return i<size?fed[i]:draft[i-size];};
        const auto key=hash(at(end-4),at(end-3),at(end-2),at(end-1));
        std::array<int,3> candidates={last[key],-1,-1};
        if(!previous.empty()){candidates[1]=previous[key][0];candidates[2]=previous[key][1];}
        int best_length=threshold-1,best=-1;
        for(int pos:candidates){
            if(pos+1>=size || pos+1<threshold)continue;
            const int limit=std::min({48,end,pos+1});
            int match=0;
            while(match<limit && fed[pos-match]==at(end-1-match))++match;
            if(match>best_length){best=pos;best_length=match;}
        }
        if(best<0)return count;
        const int extra=std::min(cap-count,size-best-1);
        std::copy_n(fed.data()+best+1,extra,draft+count);
        return count+extra;
    }

  private:
    void update(const std::vector<int32_t>& fed) {
        const int n = static_cast<int>(fed.size());
        for (; indexed < n; ++indexed) {
            if (indexed >= 3) {
                const auto key = hash(fed[indexed - 3], fed[indexed - 2], fed[indexed - 1], fed[indexed]);
                if (!previous.empty())
                    previous[key] = {last[key], previous[key][0]};
                last[key] = indexed;
            }
        }
    }
    size_t hash(uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
        uint32_t x = ((a * 16777619u ^ b) * 16777619u ^ c) * 16777619u ^ d;
        return ((x ^ (x >> 16)) * 0x9e3779b1u) & (last.size() - 1);
    }
    int indexed = 0;
    std::vector<int32_t> last;
    std::vector<std::array<int32_t, 2>> previous;
};
