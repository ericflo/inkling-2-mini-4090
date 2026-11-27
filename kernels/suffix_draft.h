#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// Index the history by both two and four token endings. Confidence along a
// proposed continuation comes from the votes of matching occurrences.
class SuffixDraft {
    struct Match { int end; int length; int weight; };
    std::vector<int> heads2, heads4, prev2, prev4;
    int depth, threshold, floor, mode;

    size_t bucket(uint32_t a, uint32_t b) const {
        uint32_t h = (a * 16777619u) ^ b;
        return ((h ^ (h >> 16)) * 0x9e3779b1u) & (heads2.size()-1);
    }
    // Re-query the committed history after every proposed token. A new match
    // can continue a command even when its pieces occurred in different turns.
    int chained(const std::vector<int32_t>& fed,int32_t* draft,int cap) const {
        const int n=static_cast<int>(fed.size());
        auto at=[&](int p){return p<n?fed[p]:draft[p-n];};
        int k=1;
        for(;k<cap;++k) {
            const int end=n+k;
            std::array<int32_t,64> candidates{};
            std::array<int,64> weights{};
            int used=0,total=0,best=0,longest=0,occurrences=0;
            auto vote=[&](int pos,const std::vector<int>& chain,int required) {
                for(int i=0;i<depth && pos>=1;++i,pos=chain[pos]) {
                    if(pos+1>=n || fed[pos]!=at(end-1) || fed[pos-1]!=at(end-2))continue;
                    int length=2;
                    while(length<48 && length<=pos && length<end && fed[pos-length]==at(end-1-length))++length;
                    if(length<required)continue;
                    const int id=fed[pos+1];
                    int j=0;while(j<used && candidates[j]!=id)++j;
                    if(j==used)candidates[used++]=id;
                    const int w=(1<<std::min(13,length-2))*(n-pos<1024?2:1);
                    weights[j]+=w;total+=w;++occurrences;longest=std::max(longest,length);
                    if(weights[j]>weights[best])best=j;
                }
            };
            const auto key4=bucket(uint32_t(at(end-4))*16777619u^at(end-3),uint32_t(at(end-2))*16777619u^at(end-1));
            vote(heads4[key4],prev4,4);
            if(!used && floor<=3)vote(heads2[bucket(at(end-2),at(end-1))],prev2,floor);
            if(!used || weights[best]*100<threshold*total || (longest==2 && occurrences<2))break;
            // Keep some of the actual request context in a speculative match.
            if(mode==4 && k>=longest)break;
            draft[k]=candidates[best];
        }
        return k;
    }
  public:
    SuffixDraft(size_t tokens, int search, int confidence, int min_match, int variant)
        : depth(std::clamp(search,1,64)), threshold(confidence), floor(min_match), mode(variant) {
        size_t slots = 4096;
        while (slots < tokens && slots < (1u<<20)) slots *= 2;
        heads2.assign(slots,-1); heads4.assign(slots,-1);
        prev2.reserve(tokens+256); prev4.reserve(tokens+256);
    }
    int propose(const std::vector<int32_t>& fed, int32_t next, int32_t* draft, int cap) {
        const int n = static_cast<int>(fed.size());
        for (int i = static_cast<int>(prev2.size()); i < n; ++i) {
            int p2=-1, p4=-1;
            if (i >= 1) {
                auto& head = heads2[bucket(fed[i-1],fed[i])];
                p2=head; head=i;
                if (i >= 3) {
                    auto& wide = heads4[bucket(fed[i-3]*16777619u^fed[i-2],fed[i-1]*16777619u^fed[i])];
                    p4=wide; wide=i;
                }
            }
            prev2.push_back(p2); prev4.push_back(p4);
        }
        draft[0]=next;
        if (n < 3 || cap < 2) return 1;
        if(mode>=3)return chained(fed,draft,cap);
        std::array<Match,64> matches;
        int count=0, best=0;
        auto collect = [&](int at,const std::vector<int>& chain,int required) {
            for (int i=0; i<depth && at>=1; ++i,at=chain[at]) {
                if(at+1>=n || fed[at]!=next || fed[at-1]!=fed[n-1]) continue;
                int len=2;
                while(len<48 && len<=at && len<=n && fed[at-len]==fed[n-len]) ++len;
                if(len<required) continue;
                int weight=1<<std::min(13,len-2);
                if(mode==1 && n-at<512) weight*=2;
                matches[count++]={at,len,weight};
                best=std::max(best,len);
            }
        };
        collect(heads4[bucket(fed[n-3]*16777619u^fed[n-2],fed[n-1]*16777619u^next)],prev4,4);
        if(!count && floor<=3) collect(heads2[bucket(fed[n-1],next)],prev2,floor);
        if(!count) return 1;
        if(mode==2){
            auto chosen=std::max_element(matches.begin(),matches.begin()+count,[](auto a,auto b){return a.length<b.length;});
            int k=std::min({cap,n-chosen->end,best<8?std::max(2,best-1):cap});
            std::copy_n(fed.data()+chosen->end+1,k-1,draft+1);
            return k;
        }
        int steps=1;
        for(;steps<cap;++steps){
            std::array<int32_t,64> choices;
            std::array<int,64> votes{};
            int distinct=0,total=0,winner=0;
            for(int j=0;j<count;++j){
                const auto& m=matches[j];
                if(!m.weight || m.end+steps>=n) continue;
                int32_t tok=fed[m.end+steps];
                int idx=0;
                while(idx<distinct && choices[idx]!=tok) ++idx;
                if(idx==distinct) choices[distinct++]=tok;
                votes[idx]+=m.weight;
                total+=m.weight;
                if(votes[idx]>votes[winner]) winner=idx;
            }
            if(!distinct || 100*votes[winner]<threshold*total) break;
            if(best<4 && steps>=best) break;
            if(best<8 && steps>=best && votes[winner] <= (1<<std::min(13,best-2))) break;
            draft[steps]=choices[winner];
            for(int j=0;j<count;++j) {
                auto& m=matches[j];
                if(m.end+steps>=n || fed[m.end+steps]!=draft[steps]) m.weight=0;
            }
        }
        return steps;
    }
};
