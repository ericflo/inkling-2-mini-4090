#pragma once
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <cuda_runtime.h>

// Keep the large private snapshot pageable. Only these two transfer buffers are pinned.
class InklingPrefixCopy {
    struct Transfer {
        void* buffer=nullptr;
        cudaEvent_t ready=nullptr;
        unsigned char* destination=nullptr;
        size_t bytes=0;
        bool active=false;
    };
    Transfer transfers_[2];
    cudaStream_t stream_=nullptr;
    size_t capacity_,next_=0;
    static void check(cudaError_t status) {
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    }
    void drain(Transfer& t) {
        if(!t.active)return;
        check(cudaEventSynchronize(t.ready));
        if(t.destination)std::memcpy(t.destination,t.buffer,t.bytes);
        t.destination=nullptr;
        t.active=false;
    }
    void release() {
        if(stream_)cudaStreamSynchronize(stream_);
        for(auto& t:transfers_) {
            if(t.ready)cudaEventDestroy(t.ready);
            if(t.buffer)cudaFreeHost(t.buffer);
        }
        if(stream_)cudaStreamDestroy(stream_);
    }
public:
    explicit InklingPrefixCopy(size_t capacity):capacity_(capacity) {
        try {
            check(cudaDeviceSynchronize());
            check(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking));
            for(auto& t:transfers_) {
                check(cudaMallocHost(&t.buffer,capacity_));
                check(cudaEventCreateWithFlags(&t.ready,cudaEventDisableTiming));
            }
        } catch(...) { release();throw; }
    }
    InklingPrefixCopy(const InklingPrefixCopy&)=delete;
    InklingPrefixCopy& operator=(const InklingPrefixCopy&)=delete;
    ~InklingPrefixCopy(){release();}
    void download(unsigned char* dst,const unsigned char* src,size_t bytes) {
        for(size_t offset=0;offset<bytes;) {
            auto& t=transfers_[next_++ % 2];
            drain(t);
            t.bytes=std::min(capacity_,bytes-offset);
            check(cudaMemcpyAsync(t.buffer,src+offset,t.bytes,cudaMemcpyDeviceToHost,stream_));
            check(cudaEventRecord(t.ready,stream_));
            t.destination=dst+offset;t.active=true;offset+=t.bytes;
        }
    }
    void upload(unsigned char* device,const unsigned char* source,size_t bytes) {
        for(size_t offset=0;offset<bytes;) {
            auto& t=transfers_[next_++ % 2];
            drain(t);
            t.bytes=std::min(capacity_,bytes-offset);
            std::memcpy(t.buffer,source+offset,t.bytes);
            check(cudaMemcpyAsync(device+offset,t.buffer,t.bytes,cudaMemcpyHostToDevice,stream_));
            check(cudaEventRecord(t.ready,stream_));
            t.active=true;offset+=t.bytes;
        }
    }
    void read_upload(unsigned char* device,FILE* file,size_t bytes) {
        for(size_t offset=0;offset<bytes;) {
            auto& t=transfers_[next_++ % 2];
            drain(t);
            t.bytes=std::min(capacity_,bytes-offset);
            if(std::fread(t.buffer,1,t.bytes,file)!=t.bytes)throw std::runtime_error("short GGUF device tensor");
            check(cudaMemcpyAsync(device+offset,t.buffer,t.bytes,cudaMemcpyHostToDevice,stream_));
            check(cudaEventRecord(t.ready,stream_));
            t.active=true;offset+=t.bytes;
        }
    }
    void finish(){for(auto& t:transfers_)drain(t);}
};
