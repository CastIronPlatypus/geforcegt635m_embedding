// OpenCL 1.1 kernels for Qwen3-Embedding on Fermi (GF108).
//
// Q8_0 matrices are repacked at load time into a tiled layout that lets one lane
// own a whole output row while the warp still reads contiguous memory:
//
//   LO[((row/32)*nblk + b)*512 + (row%32)*16 + i] = weight(row, b*32 + i)      i < 16
//   HI[((row/32)*nblk + b)*512 + (row%32)*16 + i] = weight(row, b*32 + 16 + i)
//   ST[((row/32)*nblk + b)*32 + (row%32)]         = scale(row, b)
//
// A warp covers rows t*32 .. t*32+31, so a vload16 spans 512 contiguous bytes.
// Every lane accumulates its own row in registers, so there is no cross-lane
// reduction, no partial buffer and no second pass over the output. Splitting
// each 32-byte block into LO/HI halves is what makes both loads fully
// coalesced; interleaving them costs half the memory efficiency.
//
// Token batches are handled by keeping one accumulators vector per token, so a
// single sweep of the weights serves up to four tokens.

inline float4 dot16x4(char16 q, float4 a, float4 b, float4 c, float4 d) {
    return (float4)(
        (float)q.s0 * a.x + (float)q.s4 * b.x + (float)q.s8 * c.x + (float)q.sc * d.x,
        (float)q.s1 * a.y + (float)q.s5 * b.y + (float)q.s9 * c.y + (float)q.sd * d.y,
        (float)q.s2 * a.z + (float)q.s6 * b.z + (float)q.sa * c.z + (float)q.se * d.z,
        (float)q.s3 * a.w + (float)q.s7 * b.w + (float)q.sb * c.w + (float)q.sf * d.w);
}

// One 32-weight block of a row dotted against 32 activations.
inline float4 dotblk_g(char16 q0, char16 q1, __global const float *xp) {
    float4 p0 = vload4(0, xp), p1 = vload4(1, xp), p2 = vload4(2, xp), p3 = vload4(3, xp);
    float4 r = dot16x4(q0, p0, p1, p2, p3);
    p0 = vload4(4, xp); p1 = vload4(5, xp); p2 = vload4(6, xp); p3 = vload4(7, xp);
    return r + dot16x4(q1, p0, p1, p2, p3);
}

inline float4 dotblk_l(char16 q0, char16 q1, __local const float *xp) {
    float4 p0 = vload4(0, xp), p1 = vload4(1, xp), p2 = vload4(2, xp), p3 = vload4(3, xp);
    float4 r = dot16x4(q0, p0, p1, p2, p3);
    p0 = vload4(4, xp); p1 = vload4(5, xp); p2 = vload4(6, xp); p3 = vload4(7, xp);
    return r + dot16x4(q1, p0, p1, p2, p3);
}

// Single token: activations are read straight from global memory (every lane of
// the warp reads the same words, so they are a broadcast served from L1). No
// local memory and no barriers keeps warps free to slide past each other.
__kernel void matmul_q8_t1(__global const uchar *LO,
                           __global const uchar *HI,
                           __global const float *ST,
                           __global const float *x,
                           __global float *y,
                           int rows,
                           int nblk,
                           int tok_off,
                           int x_stride,
                           int add_res) {
    const int gid = (int)get_global_id(0);
    if (gid >= rows) return;
    const size_t wb = ((size_t)(gid >> 5) * nblk) * 512 + (size_t)(gid & 31) * 16;
    const size_t so = ((size_t)(gid >> 5) * nblk) * 32 + (size_t)(gid & 31);
    const __global float *xp = x + (size_t)tok_off * x_stride;
    float4 acc = (float4)0;
    for (int cb = 0; cb < nblk; ++cb) {
        const size_t o = wb + (size_t)cb * 512;
        const char16 q0 = as_char16(vload16(0, LO + o));
        const char16 q1 = as_char16(vload16(0, HI + o));
        acc += dotblk_g(q0, q1, xp + (cb << 5)) * ST[so + (size_t)cb * 32];
    }
    const float s = acc.x + acc.y + acc.z + acc.w;
    const size_t yi = (size_t)tok_off * rows + gid;
    y[yi] = add_res ? y[yi] + s : s;
}

// Two or more tokens: the activation block is the same for every row in the
// work-group, so it is staged in local memory once per block and shared.
// Two local slots are alternated, so one barrier per block is enough: the next
// block writes the other slot while warps still read the current one.
//
// Accumulators are named registers, never an indexed array: a private array
// with a runtime index is rejected by this driver's shader translator.
#define ACC_1(SC) acc0 += dotblk_l(q0, q1, XL + xlo + 0 * 32) * (SC);
#define ACC_2(SC) ACC_1(SC) acc1 += dotblk_l(q0, q1, XL + xlo + 1 * 32) * (SC);
#define ACC_3(SC) ACC_2(SC) acc2 += dotblk_l(q0, q1, XL + xlo + 2 * 32) * (SC);
#define ACC_4(SC) ACC_3(SC) acc3 += dotblk_l(q0, q1, XL + xlo + 3 * 32) * (SC);

#define STG(TOK) XL[xlo + (TOK) * 32 + lid] = \
    x[(size_t)(tok_off + (TOK)) * x_stride + (size_t)(cb << 5) + lid];

#define WR(TOK, ACC) y[(size_t)(tok_off + (TOK)) * rows + row] = \
    add_res ? y[(size_t)(tok_off + (TOK)) * rows + row] + (ACC).x + (ACC).y + (ACC).z + (ACC).w \
            : (ACC).x + (ACC).y + (ACC).z + (ACC).w;

#define DEF_MULTI(NAME, NT, ACCSTMT, STGSTMT, WSTMT)                                     \
__kernel void NAME(__global const uchar *LO,                                             \
                   __global const uchar *HI,                                             \
                   __global const float *ST,                                             \
                   __global const float *x,                                              \
                   __global float *y,                                                    \
                   int rows,                                                             \
                   int nblk,                                                             \
                   int tok_off,                                                          \
                   int x_stride,                                                         \
                   int add_res) {                                                        \
    const int lid = (int)get_local_id(0);                                                \
    const int gid = (int)get_global_id(0);                                               \
    const int row = gid < rows ? gid : rows - 1;                                         \
    const int lane = row & 31;                                                           \
    __local float XL[NT * 64];                                                           \
    const size_t wb = ((size_t)(row >> 5) * nblk) * 512 + (size_t)lane * 16;             \
    const size_t so = ((size_t)(row >> 5) * nblk) * 32 + (size_t)lane;                   \
    float4 acc0 = (float4)0, acc1 = (float4)0, acc2 = (float4)0, acc3 = (float4)0;        \
    for (int cb = 0; cb < nblk; ++cb) {                                                  \
        const int xlo = (cb & 1) * NT * 32;                                              \
        if (lid < 32) { STGSTMT }                                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                    \
        const size_t o = wb + (size_t)cb * 512;                                          \
        const char16 q0 = as_char16(vload16(0, LO + o));                                 \
        const char16 q1 = as_char16(vload16(0, HI + o));                                 \
        const float sc = ST[so + (size_t)cb * 32];                                       \
        ACCSTMT                                                                          \
    }                                                                                    \
    if (gid < rows) { WSTMT }                                                            \
}

DEF_MULTI(matmul_q8_t2, 2, ACC_2(sc), STG(0) STG(1), WR(0, acc0) WR(1, acc1))
DEF_MULTI(matmul_q8_t4, 4, ACC_4(sc), STG(0) STG(1) STG(2) STG(3),
          WR(0, acc0) WR(1, acc1) WR(2, acc2) WR(3, acc3))

// There is no three-token kernel: this driver's shader translator rejects that
// shape outright, whatever it contains. A three-token remainder runs on the
// four-slot kernel with one slack token, which costs a few per cent of ALU and
// no extra memory traffic.

// x[t] = dequant(token_embd[tokens[t]]), one work-group per token.
__kernel void embed_q8(__global const uchar *LO,
                       __global const uchar *HI,
                       __global const float *ST,
                       __global const int *tokens,
                       __global float *x,
                       const int cols) {
    const int t = get_group_id(0);
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    const int nblk = cols >> 5;
    const int row = tokens[t];
    const size_t wb = ((size_t)(row >> 5) * nblk) * 512 + (size_t)(row & 31) * 16;
    const size_t so = ((size_t)(row >> 5) * nblk) * 32 + (size_t)(row & 31);
    __global float *out = x + (size_t)t * cols;
    for (int b = lid; b < nblk; b += ls) {
        const float d = ST[so + (size_t)b * 32];
        const size_t o = wb + (size_t)b * 512;
        for (int i = 0; i < 16; ++i) {
            out[b * 32 + i] = d * (float)(signed char)LO[o + i];
            out[b * 32 + 16 + i] = d * (float)(signed char)HI[o + i];
        }
    }
}

void block_reduce(__local float *red, int lid, int ls) {
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls >> 1; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// RMSNorm over rows of length n. The input and output row offsets differ for
// the final norm, which reads the last token but writes a one-row buffer.
__kernel void rmsnorm(__global const float *x,
                      __global const float *w,
                      __global float *out,
                      int n,
                      float eps,
                      int in_base,
                      int out_base) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    __global const float *xr = x + (size_t)(in_base + r) * n;
    __local float red[256];
    float ss = 0.0f;
    for (int c = lid; c < n; c += ls) ss += xr[c] * xr[c];
    red[lid] = ss;
    block_reduce(red, lid, ls);
    const float inv = rsqrt(red[0] / (float)n + eps);
    __global float *orow = out + (size_t)(out_base + r) * n;
    for (int c = lid; c < n; c += ls) orow[c] = xr[c] * inv * w[c];
}

// Per-head RMSNorm followed by NeoX-style RoPE for Q and K together.
// One work-group per (token, head). `qkv` holds per-token slices of
// [q (H*D) | k (HK*D) | v (HK*D)], so k starts at `k_off` within each token.
__kernel void qk_norm_rope(__global float *qkv,
                           __global const float *q_norm,
                           __global const float *k_norm,
                           int H,
                           int HK,
                           int D,
                           float eps,
                           float theta,
                           int token_stride,
                           int k_off) {
    const int g = (int)get_group_id(0);
    const int tot = H + HK;
    const int pos = g / tot;
    const int idx = g - pos * tot;
    const int lid = (int)get_local_id(0);
    const int ls = (int)get_local_size(0);
    int head, off;
    __global const float *w;
    if (idx < H) {
        head = idx;
        off = 0;
        w = q_norm;
    } else {
        head = idx - H;
        off = k_off;
        w = k_norm;
    }
    __global float *p = qkv + (size_t)pos * token_stride + off + (size_t)head * D;
    __local float red[256];
    float ss = 0.0f;
    for (int c = lid; c < D; c += ls) ss += p[c] * p[c];
    red[lid] = ss;
    block_reduce(red, lid, ls);
    const float inv = rsqrt(red[0] / (float)D + eps);
    for (int c = lid; c < D; c += ls) p[c] = p[c] * inv * w[c];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int hstep = D / 2;
    if (lid < hstep) {
        const float freq = pow(theta, -2.0f * (float)lid / (float)D);
        const float a = (float)pos * freq;
        const float cs = cos(a), sn = sin(a);
        const float x0 = p[lid], x1 = p[lid + hstep];
        p[lid] = x0 * cs - x1 * sn;
        p[lid + hstep] = x0 * sn + x1 * cs;
    }
}

// Causal attention for one (token, head). Local size must equal D.
// Reads Q, K and V from the combined per-token qkv slice and writes a
// contiguous [n][H][D] output buffer.
__kernel void attention(__global const float *qkv,
                        __global float *out,
                        int n,
                        int H,
                        int HK,
                        int D,
                        int token_stride,
                        int k_off,
                        int v_off,
                        __local float *scores,
                        __local float *red) {
    const int g = (int)get_group_id(0);
    const int i = g / H;
    const int hh = g - i * H;
    const int kvh = hh / (H / HK);
    const int lid = (int)get_local_id(0);
    __global const float *qi = qkv + (size_t)i * token_stride + (size_t)hh * D;
    __global const float *kb = qkv + k_off;
    __global const float *vb = qkv + v_off;

    for (int j = lid; j <= i; j += D) {
        __global const float *kj = kb + (size_t)j * token_stride + (size_t)kvh * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += qi[d] * kj[d];
        scores[j] = acc * rsqrt((float)D);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        float mx = -1e30f;
        for (int j = 0; j <= i; ++j) mx = fmax(mx, scores[j]);
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float e = exp(scores[j] - mx);
            scores[j] = e;
            sum += e;
        }
        red[0] = mx;
        red[1] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float sum = red[1];
    if (lid < D) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            acc += (scores[j] / sum) * vb[(size_t)j * token_stride + (size_t)kvh * D + lid];
        }
        out[((size_t)i * H + hh) * D + lid] = acc;
    }
}

// gate = silu(gate) * up, in place on the combined [gate | up] per-token slice.
__kernel void swiglu(__global float *gu, int n, int ff) {
    const int total = n * ff;
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    const int t = i / ff;
    const int c = i - t * ff;
    __global float *base = gu + (size_t)t * 2 * (size_t)ff;
    const float g = base[c];
    base[c] = (g / (1.0f + exp(-g))) * base[ff + c];
}

__kernel void l2norm(__global float *v, int n) {
    const int lid = get_local_id(0);
    const int ls = get_local_size(0);
    __local float red[256];
    float ss = 0.0f;
    for (int i = lid; i < n; i += ls) ss += v[i] * v[i];
    red[lid] = ss;
    block_reduce(red, lid, ls);
    if (lid == 0) red[0] = rsqrt(red[0]);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < n; i += ls) v[i] *= red[0];
}
