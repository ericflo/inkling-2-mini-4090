#pragma once
#include <cstdint>
bool inkling_fa2_quality(void* stream,const float* q,const char* k,const char* v,const int64_t* pos,
             const float* rel,const float* rt,const float* sinks,float* part,int t,int cells,int splits,int extent,float scale);

void inkling_fa2_request_boundary();
void inkling_fa2_prepare_slot(const char* k,const char* v,int slot,int cells,int extent);
