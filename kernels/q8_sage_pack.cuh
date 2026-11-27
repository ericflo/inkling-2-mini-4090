// Each lane reads a pair of Q8 cache channels. Keeping their FP8 values paired
// gives the shared-memory transpose a 33-bank-word pitch between channel pairs.
__global__ void quant_cache_q8_pairs(const char* k, const char* v, int8_t* ko, int8_t* vo,
                                     float* scales, int heads, int per_split) {
    const int first = blockIdx.x * 64, h = blockIdx.y;
    constexpr int pairs = D / 2, work = 64 * pairs / threads;
    float2 kvals[work];
    float peak = 0.f;
    __shared__ uint16_t transpose[pairs][66];
    __shared__ float partial[threads / 32];
#pragma unroll
    for (int step = 0; step < work; ++step) {
        const int i = step * threads + threadIdx.x, r = i / pairs, c = i % pairs;
        const size_t row = (size_t(first + r) * heads + h) * 136;
        const int block = (c / 16) * 34, offset = 2 + (c % 16) * 2;
        const char* kb = k + row + block;
        const char* vb = v + row + block;
        const char2 key = *reinterpret_cast<const char2*>(kb + offset);
        const char2 val = *reinterpret_cast<const char2*>(vb + offset);
        const float kd = __half2float(*reinterpret_cast<const half*>(kb));
        const float vd = __half2float(*reinterpret_cast<const half*>(vb));
        kvals[step] = make_float2(kd * key.x, kd * key.y);
        peak = fmaxf(peak, fmaxf(fabsf(kvals[step].x),fabsf(kvals[step].y)));
        const int m = r % 16, perm = (r / 16) * 16 + (m / 8) * 2 + ((m / 2) % 4) * 4 + m % 2;
        transpose[c][perm] = __nv_cvt_float2_to_fp8x2(make_float2(vd * val.x, vd * val.y), __NV_SATFINITE, __NV_E4M3);
    }
    const float ds = max_abs(peak, partial);
    if (!threadIdx.x)
        scales[((first / per_split) * heads + h) * (per_split / 64) + (first % per_split) / 64] = ds;
#pragma unroll
    for (int step = 0; step < work; ++step) {
        const int i = step * threads + threadIdx.x;
        auto* kp = reinterpret_cast<char2*>(ko) + ((first + i/pairs) * heads + h) * pairs + i % pairs;
        *kp = make_char2((int8_t)__float2int_rn(kvals[step].x / ds), (int8_t)__float2int_rn(kvals[step].y / ds));
        const int col = i / 32, r = 2 * (i % 32), shift = 8 * (col % 2);
        auto* vp = reinterpret_cast<uchar2*>(vo+(((first/per_split)*heads+h)*D+col)*per_split+first%per_split+r);
        *vp = make_uchar2(transpose[col/2][r] >> shift, transpose[col/2][r+1] >> shift);
    }
}
