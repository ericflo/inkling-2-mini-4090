#include "../kernels/prefix_readahead.h"
#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const int lanes = std::stoi(argv[2]);
    uint64_t bytes = 0, hash = 0;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = lanes
        ? inkling_xxh3_parallel_file(argv[1], bytes, hash, {}, lanes)
        : inkling_xxh3_file(argv[1], bytes, hash, {});
    if (!ok) return 2;
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << bytes << " " << hash << " " << seconds << "\n";
}
