#include "packed_encoding.cuh"
#include "ggml-cuda/mmf.cuh"

namespace inkling_head {
struct ReadBfloatPair {
    Encoding weights;
    __device__ __forceinline__ nv_bfloat162 operator()(int row,int pair) const {
        const ushort2 bits=decode_pair(weights,row,2*pair);
        return __halves2bfloat162(__ushort_as_bfloat16(bits.x),__ushort_as_bfloat16(bits.y));
    }
};
template<int Tokens> static void project(Encoding w,const float* x,float* y,int rows,cudaStream_t stream) {
    // Match ggml's 2,304-wide BF16 kernel: six warps reach its three-iteration minimum.
    // Keep the same K partitions, MMA instructions and FP32 sum across those warps.
    constexpr int warps=6, row_tile=32, pairs_per_row=1152;
    constexpr int shared=warps*16*(32+4)*sizeof(nv_bfloat162);
    mul_mat_f<nv_bfloat162,row_tile,Tokens,warps,false,ReadBfloatPair>
        <<<rows/row_tile,dim3(32,warps),shared,stream>>>(nullptr,x,nullptr,y,
            pairs_per_row,Tokens,1,pairs_per_row,pairs_per_row,rows,0,0,1,0,0,0,1,0,0,0,{w});
}
void multiply_packed_mma(Encoding w,const float* x,float* y,int rows,int tokens,cudaStream_t stream) {
    switch(tokens) {
        case 2: return project<2>(w,x,y,rows,stream);
        case 3: return project<3>(w,x,y,rows,stream);
        case 4: return project<4>(w,x,y,rows,stream);
        case 5: return project<5>(w,x,y,rows,stream);
        case 6: return project<6>(w,x,y,rows,stream);
        case 7: return project<7>(w,x,y,rows,stream);
        case 8: return project<8>(w,x,y,rows,stream);
        default: GGML_ABORT("packed target MMA requires two through eight tokens");
    }
}
}
