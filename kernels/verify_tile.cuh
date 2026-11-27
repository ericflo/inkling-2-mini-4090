// Full Q8 grouped-query attention for one or more consecutive positions.
template <int Tile, int Terms = 0, int PageMode = 0>
__global__ void __launch_bounds__(kDecThreads) k_attn_dec_q8_tile(const float* __restrict__ q, const char* __restrict__ K,
        const char* __restrict__ V, const float* __restrict__ mask, float* __restrict__ part, int cells, int T, int nh,
        long k_nb1, long k_nb2, long v_nb1, long v_nb2, float scale,
        const float* __restrict__ relb, const float* __restrict__ Rt, const float* __restrict__ sinks,
        const int* __restrict__ rp, long rp_s1, long mask_s1, int nrel, const int64_t* __restrict__ pos, int ext) {
    constexpr int HD = 128, PL = 4, R = Tile * 3;
    constexpr int KW = 34;
    constexpr bool Paged = PageMode != 0;
    const int g = blockIdx.x, first = blockIdx.y * Tile, sp = blockIdx.z;
    auto token = [&](int row) { return min(first + row / 3, T - 1); };
    auto head = [&](int row) { return (size_t)token(row) * nh + g * 3 + row % 3; };
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int sealed = Paged && pos[0] >= 8192 ? ((int)pos[0]-8)/32*32 : 0;
    const int nch = (cells + kDecChunk - 1) / kDecChunk, per = (nch + (int) gridDim.z - 1) / (int) gridDim.z;
    const int jb = sp * per * kDecChunk, je = min(cells, jb + per * kDecChunk);
    // Most splits in a long context contain only sealed pages. Compile the
    // address calculations for that region without a raw-tail branch per load.
    if constexpr (PageMode == 2) { if (je > sealed) return; }
    if constexpr (PageMode == 3) { if (je <= sealed) return; }
    __shared__ float qs[R][HD], rss[R][32], ps[kDecWarps][R][32];
    for (int i = threadIdx.x; i < R * HD; i += kDecThreads) {
        const int rr = i / HD, e = i % HD;
        qs[rr][e] = q[(head(rr)) * HD + e] * scale;
    }
    for (int i = threadIdx.x; i < R * 32; i += kDecThreads) {
        const int rr = i / 32, k = i % 32;
        rss[rr][k] = k < nrel ? Rt[(head(rr)) * nrel + k] : 0.0f;
    }
    float sk[R], m[R], lp[R], acc[R][PL];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        sk[rr] = sinks[head(rr)];
        m[rr] = -INFINITY; lp[rr] = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) acc[rr][i] = 0.0f;
    }
    __syncthreads();
    auto bias = [&](int row, int distance) {
        const float4* weights = reinterpret_cast<const float4*>(relb + (size_t)distance * nrel);
        float value = 0.f;
        for (int j = 0; j < nrel / 4; ++j) {
            const auto f = weights[j];
            value = fmaf(f.x, rss[row][4*j], fmaf(f.y, rss[row][4*j+1], fmaf(f.z, rss[row][4*j+2], fmaf(f.w, rss[row][4*j+3], value))));
        }
        return value;
    };
    __shared__ float far_bias[R];
    if (threadIdx.x < R) far_bias[threadIdx.x] = bias(threadIdx.x, ext);
    __syncthreads();
    // The cache stays in its original Q8_0 format. Represent each 32-channel
    // query subvector as a leading signed byte plus successive residuals.
    constexpr int terms = Terms > 0 ? Terms : 1;
    __shared__ __align__(16) int8_t digit[4][8][terms][32];
    __shared__ float query_scale[4][8];
    __shared__ float scores[kDecWarps][32][8];
    if constexpr (Terms > 0) {
        for (int group = w; group < 32; group += kDecWarps) {
            const int segment = group / 8, row = group % 8;
            float value = row < R ? qs[row][segment*32+lane] : 0.f;
            const float peak = warp_max(fabsf(value));
            float factor = peak > 0.f ? peak / 127.f : 1.f;
            if (!lane) query_scale[segment][row] = factor;
#pragma unroll
            for (int term=0;term<terms;++term) {
                int q = max(-127,min(127,__float2int_rn(value/factor)));
                digit[segment][row][term][lane] = (int8_t)q;
                value = fmaf(-(float)q, factor, value);
                factor *= (1.f/254.f);
            }
        }
        __syncthreads();
    }
    for (int c0 = jb + w * 32; c0 < je; c0 += kDecWarps * 32) {
        const int j = c0 + lane;
        float sc[R];
        if constexpr (Terms == 0) {
#pragma unroll
            for (int rr = 0; rr < R; ++rr) sc[rr] = -INFINITY;
            uint32_t kw[KW];
            if (j < je) {   // issued with the mask load (not after it): a masked cell's row is read but unused
                if (PageMode == 2 || (Paged && j < sealed)) {
                    const uint32_t* page = reinterpret_cast<const uint32_t*>(K)+((size_t)(j/32)*(nh/3)+g)*32*34;
#pragma unroll
                    for (int i=0;i<34;++i) kw[i]=page[i*32+j%32];
                } else {
                const uint2* k2 = reinterpret_cast<const uint2*>(K + (size_t) j * k_nb2 + (size_t) g * k_nb1);
#pragma unroll
                for (int i = 0; i < KW / 2; ++i) { const uint2 x = k2[i]; kw[2 * i] = x.x; kw[2 * i + 1] = x.y; }
                }
            }
            if (j < je) {
                float dot[R];
#pragma unroll
                for (int rr = 0; rr < R; ++rr) dot[rr] = 0.0f;
#pragma unroll
                for (int b = 0; b < HD / 32; ++b) {
                    const int bo = b * 34;
                    const float d = kh16(kw, bo);
                    float pb[R] = {};
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float quant = (float)(int8_t)kb8(kw, bo + 2 + i);
#pragma unroll
                        for (int rr = 0; rr < R; ++rr) pb[rr] = fmaf(qs[rr][b*32+i], quant, pb[rr]);
                    }
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) dot[rr] = fmaf(d, pb[rr], dot[rr]);
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int64_t distance = pos[token(rr)] - j;
                    if (distance >= 0) {
                        const float bs = distance >= ext ? far_bias[rr] : bias(rr, (int)distance);
                        sc[rr] = __fsub_rn(dot[rr] + bs, sk[rr]);
                    }
                }
            }
        } else {
            const int group_lane = lane >> 2, inner = 4*(lane & 3);
            for (int half_warp=0;half_warp<2;++half_warp) {
                float dots[4]={};
#pragma unroll
                for (int segment=0;segment<4;++segment) {
                    const int row0 = min(c0 + half_warp*16 + group_lane, je-1);
                    const int row1 = min(c0 + half_warp*16 + group_lane+8, je-1);
                    const char* block0 = K+(size_t)row0*k_nb2+(size_t)g*k_nb1+segment*34;
                    const char* block1 = K+(size_t)row1*k_nb2+(size_t)g*k_nb1+segment*34;
                    const float kscale[2]={__half2float(*reinterpret_cast<const half*>(block0)),__half2float(*reinterpret_cast<const half*>(block1))};
                    uint32_t av[4];
#pragma unroll
                    for(int z=0;z<4;++z){
                        const char* ptr=(z&1?block1:block0)+2+inner+(z>=2?16:0);
                        auto u=reinterpret_cast<const unsigned short*>(ptr);
                        av[z]=(uint32_t)u[0]|((uint32_t)u[1]<<16);
                    }
                    float local[4]={};
#pragma unroll
                    for(int term=Terms-1;term>=0;--term){
                        const uint32_t* qb=reinterpret_cast<const uint32_t*>(&digit[segment][group_lane][term][inner]);
                        int out[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                            : "=r"(out[0]),"=r"(out[1]),"=r"(out[2]),"=r"(out[3])
                            : "r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(qb[0]),"r"(qb[4]));
#pragma unroll
                        for(int e=0;e<4;++e)local[e]=fmaf(local[e],1.f/254.f,(float)out[e]);
                    }
#pragma unroll
                    for(int e=0;e<4;++e) {
                        int qr=2*(lane%4)+e%2;
                        dots[e]=fmaf(kscale[e/2],local[e]*query_scale[segment][qr],dots[e]);
                    }
                }
#pragma unroll
                for(int e=0;e<4;++e)scores[w][half_warp*16+group_lane+8*(e/2)][2*(lane%4)+e%2]=dots[e];
            }
            __syncwarp();
#pragma unroll
            for(int rr=0;rr<R;++rr){
                const int64_t distance=pos[token(rr)]-j;
                sc[rr]=-INFINITY;
                if(j<je && distance>=0){
                    const float bs=distance>=ext?far_bias[rr]:bias(rr,(int)distance);
                    sc[rr]=__fsub_rn(scores[w][lane][rr]+bs,sk[rr]);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const float mx = warp_max(sc[rr]);
            if (mx == -INFINITY) { ps[w][rr][lane] = 0.0f; continue; }   // warp-uniform
            const float mn = fmaxf(m[rr], mx), corr = m[rr] == -INFINITY ? 0.0f : __expf(m[rr] - mn);
            const float pv = sc[rr] == -INFINITY ? 0.0f : __expf(sc[rr] - mn);
            lp[rr] = fmaf(lp[rr], corr, pv);
#pragma unroll
            for (int i = 0; i < PL; ++i) acc[rr][i] *= corr;
            m[rr] = mn;
            ps[w][rr][lane] = pv;
        }
        __syncwarp();
        // p v: no per-cell branch (a masked cell has p = 0), so the unrolled V loads issue together
        auto pv_cell = [&](int c) {
            const char* vr = V + (size_t) (c0 + c) * v_nb2 + (size_t) g * v_nb1;
            float vf[PL];
            if (PageMode == 2 || (Paged && c0 < sealed)) {
                const int cell=c0+c;
                const char* val=V+(((size_t)(cell/32)*(nh/3)+g)*32+cell%32)*136;
                const float ds=__half2float(reinterpret_cast<const half*>(val)[lane/8]);
                const char4 quant=reinterpret_cast<const char4*>(val+8)[lane];
                vf[0]=ds*quant.x; vf[1]=ds*quant.y; vf[2]=ds*quant.z; vf[3]=ds*quant.w;
            } else kv_run<PL>(vr, lane * PL, 1, vf);
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const float pr = ps[w][rr][c];
#pragma unroll
                for (int i = 0; i < PL; ++i) acc[rr][i] = fmaf(pr, vf[i], acc[rr][i]);
            }
        };
        const int nc = min(32, je - c0);
        if (nc == 32) {
#pragma unroll 16
            for (int c = 0; c < 32; ++c) pv_cell(c);
        } else {
            for (int c = 0; c < nc; ++c) pv_cell(c);
        }
        __syncwarp();   // ps is rewritten by the next group
    }
    __shared__ float wm[kDecWarps][R], wl[kDecWarps][R], wa[kDecWarps][R][HD];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const float l = warp_sum(lp[rr]);
        if (lane == 0) { wm[w][rr] = m[rr]; wl[w][rr] = l; }
#pragma unroll
        for (int i = 0; i < PL; ++i) wa[w][rr][lane * PL + i] = acc[rr][i];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < R * (HD + 2); idx += kDecThreads) {
        const int rr = idx / (HD + 2), e = idx % (HD + 2);
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < kDecWarps; ++k) M = fmaxf(M, wm[k][rr]);
        float a = 0.0f;
        if (M != -INFINITY) {
#pragma unroll
            for (int k = 0; k < kDecWarps; ++k)
                if (wm[k][rr] != -INFINITY) a = fmaf(e < HD ? wa[k][rr][e] : wl[k][rr], __expf(wm[k][rr] - M), a);
        }
        if (first + rr / 3 >= T) continue;
        float* o = part + ((size_t)sp * T * nh + head(rr)) * (HD + 2);
        if (e < HD) o[e] = a;
        else if (e == HD) o[HD] = M;
        else o[HD + 1] = a;
    }
}
