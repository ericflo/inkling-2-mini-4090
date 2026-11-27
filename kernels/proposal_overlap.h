#pragma once
#include "suffix_draft.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include <stdexcept>

// Record the second proposal without feeding it to the model. Completed
// target continuations can then score either branch at exactly the same prefix.
struct ProposalOverlap {
    std::FILE* log=nullptr;
    std::unique_ptr<SuffixDraft> suffix;
    std::array<int32_t,8> alternate{};
    std::array<int32_t,8> tail{};
    int alternate_size=0,tail_size=0,segment=0;
    int64_t expected=-1;
    ProposalOverlap(){
        const char* path=std::getenv("INKLING_PROPOSAL_OVERLAP");
        if(path && *path){
            log=std::fopen(path,"w");
            if(!log)throw std::runtime_error("cannot open proposal overlap trace");
        }
    }
    ~ProposalOverlap(){if(log)std::fclose(log);}
    void propose(const std::vector<int32_t>& fed,int32_t next,int max_tokens) {
        if(!log)return;
        const int64_t pos=fed.size();
        if(pos!=expected || !std::equal(tail.begin(),tail.begin()+tail_size,fed.end()-tail_size)) {
            ++segment;
            suffix=std::make_unique<SuffixDraft>(fed.size()+256,32,55,2,1);
        }
        alternate_size=suffix->propose(fed,next,alternate.data(),std::min(8,max_tokens));
    }
    void record(int64_t pos,const std::vector<int32_t>& fed,const int32_t* neural,int offered,int selected,
                int committed,double draft_ms,double verify_ms,double post_ms) {
        if(!log)return;
        std::fprintf(log,"%d %lld %d %d %d %d %.4f %.4f %.4f",segment,static_cast<long long>(pos),
            offered,selected,alternate_size,committed,draft_ms,verify_ms,post_ms);
        for(int i=0;i<offered;++i)std::fprintf(log," %d",neural[i]);
        for(int i=0;i<alternate_size;++i)std::fprintf(log," %d",alternate[i]);
        for(int i=0;i<committed;++i)std::fprintf(log," %d",fed[pos+i]);
        std::fputc('\n',log);std::fflush(log);
        expected=fed.size();tail_size=std::min<size_t>(tail.size(),fed.size());
        std::copy(fed.end()-tail_size,fed.end(),tail.begin());
    }
};
