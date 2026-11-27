// Included after the lossless BF16 decoder. All scores are draft-only.
namespace column_screen {
constexpr int bins=512;
constexpr float origin=-64.f, step=.25f;
__global__ void project_hidden(const float* map,const float* x,float* latent,int rank,int tokens) {
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,t=blockIdx.y;
    if(row>=rank || t>=tokens)return;
    float sum=0.f;
    for(int j=lane;j<width;j+=32)sum=fmaf(map[size_t(row)*width+j],x[t*width+j],sum);
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!lane)latent[t*rank+row]=sum;
}
template<int Tokens> __global__ void cheap_projection(Encoding w,const int* groups,const float* latent,
        float* score,int rank,int vocab) {
    const int lane=threadIdx.x%32,row=blockIdx.x*8+threadIdx.x/32;
    if(row>=vocab)return;
    float sums[Tokens]={};
    for(int g=0;g<rank/64;++g){
        auto pair=decode_pair(w,row,groups[g]*64+lane*2);
        const float a=__uint_as_float(uint32_t(pair.x)<<16),b=__uint_as_float(uint32_t(pair.y)<<16);
#pragma unroll
        for(int t=0;t<Tokens;++t){
            auto v=reinterpret_cast<const float2*>(latent+t*rank)[g*32+lane];
            sums[t]=fmaf(a,v.x,sums[t]);sums[t]=fmaf(b,v.y,sums[t]);
        }
    }
#pragma unroll
    for(int t=0;t<Tokens;++t){
        float value=sums[t];
        for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffffu,value,d);
        if(!lane)score[size_t(t)*vocab+row]=value;
    }
}
__device__ int bin(float value){return max(0,min(bins-1,int(floorf((value-origin)/step))));}
__global__ void histogram(const float* scores,const float* bias,int* counts,int vocab) {
    __shared__ int hist[bins];
    for(int j=threadIdx.x;j<bins;j+=blockDim.x)hist[j]=0;
    __syncthreads();
    int t=blockIdx.y;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<vocab;j+=gridDim.x*blockDim.x)
        atomicAdd(hist+bin(scores[size_t(t)*vocab+j]+bias[j]),1);
    __syncthreads();
    for(int j=threadIdx.x;j<bins;j+=blockDim.x)if(hist[j])atomicAdd(counts+t*bins+j,hist[j]);
}
__global__ void cutoff(const int* counts,int* cut,int budget) {
    int t=blockIdx.x;
    if(threadIdx.x==0){
        int n=0,j=bins-1;
        for(;j>0;--j){n+=counts[t*bins+j];if(n>=budget)break;}
        cut[t]=j;
    }
}
template<int Tokens> __global__ void refine(Encoding w,const float2* x,const float* bias,
        const int* cut,float* scores,int vocab) {
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=vocab)return;
    unsigned mask=0;
#pragma unroll
    for(int t=0;t<Tokens;++t)if(bin(scores[size_t(t)*vocab+row]+bias[row])>=cut[t])mask|=1u<<t;
    if(!mask)return;
    float sums[Tokens]={};
    for(int j=lane;j<width/2;j+=32) {
        auto v=decode_pair(w,row,2*j);
        float a=__uint_as_float(uint32_t(v.x)<<16),b=__uint_as_float(uint32_t(v.y)<<16);
#pragma unroll
        for(int t=0;t<Tokens;++t)if(mask&(1u<<t)){
            auto h=x[size_t(t)*(width/2)+j];
            sums[t]=fmaf(a,h.x,sums[t]);sums[t]=fmaf(b,h.y,sums[t]);
        }
    }
#pragma unroll
    for(int t=0;t<Tokens;++t)if(mask&(1u<<t)){
        float value=sums[t];for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffffu,value,d);
        if(!lane)scores[size_t(t)*vocab+row]=value;
    }
}
}
