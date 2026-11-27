#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

// Each host page stores one contiguous range of a global cache tensor. During
// an exchange, the old page becomes a spare after its H2D read has finished.
class BranchPages {
public:
    static constexpr size_t chunk = 16ull << 20;
    static constexpr int lanes = 2;

    BranchPages(uint8_t* backing, size_t bytes, std::shared_ptr<uint8_t> spare, bool overlap)
        : spare_storage(std::move(spare)) {
        for (size_t off = 0; off < bytes; off += chunk) pages.push_back(backing + off);
        for (int i = 0; i < lanes; ++i) spare_pages[i] = spare_storage.get() + i*chunk;
        if (!overlap) return;
        if (cudaStreamCreateWithFlags(&upload,cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&download,cudaStreamNonBlocking) != cudaSuccess) return;
        for (int i=0; i<lanes; ++i)
            if (cudaEventCreateWithFlags(&freed[i],cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&saved[i],cudaEventDisableTiming) != cudaSuccess) return;
        async = true;
    }
    ~BranchPages() {
        for (auto e : freed) if (e) cudaEventDestroy(e);
        for (auto e : saved) if (e) cudaEventDestroy(e);
        if (upload) cudaStreamDestroy(upload);
        if (download) cudaStreamDestroy(download);
    }
    void copy(void* device,size_t first,size_t bytes,bool restore) {
        auto* dev = static_cast<uint8_t*>(device);
        for (size_t at=0; at<bytes; at+=chunk) {
            auto* host = pages[(first+at)/chunk];
            const size_t n=std::min(chunk,bytes-at);
            if (restore) check(cudaMemcpy(dev+at,host,n,cudaMemcpyHostToDevice));
            else check(cudaMemcpy(host,dev+at,n,cudaMemcpyDeviceToHost));
        }
    }
    void exchange(void* device,size_t first,size_t incoming,size_t outgoing) {
        auto* dev=static_cast<uint8_t*>(device);
        for (size_t at=0; at<std::max(incoming,outgoing); at+=chunk) {
            auto& current=pages[(first+at)/chunk];
            auto& spare=spare_pages[turn];
            size_t put=at<incoming ? std::min(chunk,incoming-at) : 0;
            size_t get=at<outgoing ? std::min(chunk,outgoing-at) : 0;
            if (async) {
                // Never overwrite a GPU page before reading it, or a host page until its upload completes.
                check(cudaStreamWaitEvent(download,freed[turn],0));
                if (get) check(cudaMemcpyAsync(spare,dev+at,get,cudaMemcpyDeviceToHost,download));
                check(cudaEventRecord(saved[turn],download));
                check(cudaStreamWaitEvent(upload,saved[turn],0));
                if (put) check(cudaMemcpyAsync(dev+at,current,put,cudaMemcpyHostToDevice,upload));
                check(cudaEventRecord(freed[turn],upload));
            } else {
                if (get) check(cudaMemcpy(spare,dev+at,get,cudaMemcpyDeviceToHost));
                if (put) check(cudaMemcpy(dev+at,current,put,cudaMemcpyHostToDevice));
            }
            std::swap(current,spare);
            turn=(turn+1)%lanes;
        }
    }
    void finish() {
        if (async) {check(cudaStreamSynchronize(download));check(cudaStreamSynchronize(upload));}
    }
private:
    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    std::vector<uint8_t*> pages;
    std::shared_ptr<uint8_t> spare_storage;
    std::array<uint8_t*,lanes> spare_pages{};
    std::array<cudaEvent_t,lanes> freed{},saved{};
    cudaStream_t upload=nullptr,download=nullptr;
    int turn=0;
    bool async=false;
};
