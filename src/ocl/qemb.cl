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

// One 32-weight block of a row dotted against 32 activations. Pointers are
// typed as float4 so the driver emits 128-bit loads; float* + vload4 gets
// scalarized by rusticl/nvc0.
inline float4 dotblk_g(char16 q0, char16 q1, __global const float4 *xp) {
    float4 p0 = xp[0], p1 = xp[1], p2 = xp[2], p3 = xp[3];
    float4 r = dot16x4(q0, p0, p1, p2, p3);
    p0 = xp[4]; p1 = xp[5]; p2 = xp[6]; p3 = xp[7];
    return r + dot16x4(q1, p0, p1, p2, p3);
}

inline float4 dotblk_l(char16 q0, char16 q1, __local const float4 *xp) {
    float4 p0 = xp[0], p1 = xp[1], p2 = xp[2], p3 = xp[3];
    float4 r = dot16x4(q0, p0, p1, p2, p3);
    p0 = xp[4]; p1 = xp[5]; p2 = xp[6]; p3 = xp[7];
    return r + dot16x4(q1, p0, p1, p2, p3);
}

// Single token: activations are read straight from global memory through
// aligned float4 pointers (every lane of the warp reads the same words, so
// they are served from L1). The same 4-weight chunk schedule as t2/t4 keeps
// register pressure low and is faster than the old float4-accumulator loop.
#define CHUNK1(QA, QB, QC, QD, C) do { \
    const float4 w = (float4)((float)(QA), (float)(QB), (float)(QC), (float)(QD)); \
    const float4 p = xbase[(cb << 3) + (C)]; \
    s = fma(w.x, p.x, s); s = fma(w.y, p.y, s); \
    s = fma(w.z, p.z, s); s = fma(w.w, p.w, s); \
} while (0)

__kernel void matmul_q8_t1(__global const uint4 *LO,
                           __global const uint4 *HI,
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
    const int lane = gid & 31;
    const int wb = (gid >> 5) * nblk * 32 + lane;
    const __global float4 *xbase =
        (const __global float4 *)(x + (size_t)tok_off * x_stride);
    float acc = 0.0f;
    for (int cb = 0; cb < nblk; ++cb) {
        const int o = wb + cb * 32;
        const float sc = ST[wb + cb * 32];
        float s = 0.0f;
        {
            const char16 q0 = as_char16(LO[o]);
            CHUNK1(q0.s0, q0.s1, q0.s2, q0.s3, 0);
            CHUNK1(q0.s4, q0.s5, q0.s6, q0.s7, 1);
            CHUNK1(q0.s8, q0.s9, q0.sa, q0.sb, 2);
            CHUNK1(q0.sc, q0.sd, q0.se, q0.sf, 3);
        }
        {
            const char16 q1 = as_char16(HI[o]);
            CHUNK1(q1.s0, q1.s1, q1.s2, q1.s3, 4);
            CHUNK1(q1.s4, q1.s5, q1.s6, q1.s7, 5);
            CHUNK1(q1.s8, q1.s9, q1.sa, q1.sb, 6);
            CHUNK1(q1.sc, q1.sd, q1.se, q1.sf, 7);
        }
        acc = fma(s, sc, acc);
    }
    const size_t yi = (size_t)tok_off * rows + gid;
    y[yi] = add_res ? y[yi] + acc : acc;
}

// Two or more tokens: the activation block is staged in local memory once per
// block and shared by the work-group. The inner loop walks one 4-weight chunk
// at a time so only four converted weights are live at once, and each token's
// accumulator is a scalar; this keeps register pressure low enough for good
// occupancy on the 2-SM Fermi part. Integer indices are 32-bit because every
// matrix buffer is far below 2 GiB.
#define FMA4T(ACC, W, P) do { \
    ACC = fma((W).x, (P).x, ACC); ACC = fma((W).y, (P).y, ACC); \
    ACC = fma((W).z, (P).z, ACC); ACC = fma((W).w, (P).w, ACC); \
} while (0)

#define CHUNK4B(QA, QB, QC, QD, C, O) do { \
    const float4 w = (float4)((float)(QA), (float)(QB), (float)(QC), (float)(QD)); \
    float4 p; \
    p = XL[(O) + (C)];      FMA4T(s0, w, p); \
    p = XL[(O) + 8 + (C)];  FMA4T(s1, w, p); \
    p = XL[(O) + 16 + (C)]; FMA4T(s2, w, p); \
    p = XL[(O) + 24 + (C)]; FMA4T(s3, w, p); \
} while (0)

#define CHUNK2(QA, QB, QC, QD, C) do { \
    const float4 w = (float4)((float)(QA), (float)(QB), (float)(QC), (float)(QD)); \
    float4 p; \
    p = XL[(C)];     FMA4T(s0, w, p); \
    p = XL[8 + (C)]; FMA4T(s1, w, p); \
} while (0)

__kernel void matmul_q8_t2(__global const uint4 *LO,
                           __global const uint4 *HI,
                           __global const float *ST,
                           __global const float *x,
                           __global float *y,
                           int rows,
                           int nblk,
                           int tok_off,
                           int x_stride,
                           int add_res) {
    const int lid = (int)get_local_id(0);
    const int gid = (int)get_global_id(0);
    const int row = gid < rows ? gid : rows - 1;
    const int lane = row & 31;
    __local float4 XL[16];
    __local float *XLS = (__local float *)XL;
    const int wb = (row >> 5) * nblk * 32 + lane;
    const int so = wb;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int cb = 0; cb < nblk; ++cb) {
        if (lid < 64) {
            const int tok = lid >> 5;
            const int jj = lid & 31;
            const size_t xb = (size_t)(tok_off + tok) * x_stride
                            + (size_t)(cb << 5) + jj;
            XLS[tok * 32 + jj] = x[xb];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int o = wb + cb * 32;
        const float sc = ST[so + cb * 32];
        float s0 = 0.0f, s1 = 0.0f;
        {
            const char16 q0 = as_char16(LO[o]);
            CHUNK2(q0.s0, q0.s1, q0.s2, q0.s3, 0);
            CHUNK2(q0.s4, q0.s5, q0.s6, q0.s7, 1);
            CHUNK2(q0.s8, q0.s9, q0.sa, q0.sb, 2);
            CHUNK2(q0.sc, q0.sd, q0.se, q0.sf, 3);
        }
        {
            const char16 q1 = as_char16(HI[o]);
            CHUNK2(q1.s0, q1.s1, q1.s2, q1.s3, 4);
            CHUNK2(q1.s4, q1.s5, q1.s6, q1.s7, 5);
            CHUNK2(q1.s8, q1.s9, q1.sa, q1.sb, 6);
            CHUNK2(q1.sc, q1.sd, q1.se, q1.sf, 7);
        }
        acc0 = fma(s0, sc, acc0);
        acc1 = fma(s1, sc, acc1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < rows) {
        const size_t y0 = (size_t)tok_off * rows + gid;
        const size_t y1 = y0 + rows;
        y[y0] = add_res ? y[y0] + acc0 : acc0;
        y[y1] = add_res ? y[y1] + acc1 : acc1;
    }
}

__kernel void matmul_q8_t4(__global const uint4 *LO,
                           __global const uint4 *HI,
                           __global const float *ST,
                           __global const float *x,
                           __global float *y,
                           int rows,
                           int nblk,
                           int tok_off,
                           int x_stride,
                           int add_res) {
    const int lid = (int)get_local_id(0);
    const int gid = (int)get_global_id(0);
    const int row = gid < rows ? gid : rows - 1;
    const int lane = row & 31;
    // Four K blocks staged per barrier: 4 blocks x 4 tokens x 32 floats.
    __local float4 XL[128];
    __local float *XLS = (__local float *)XL;
    const int wb = (row >> 5) * nblk * 32 + lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int tok = lid >> 5;
    const int jj = lid & 31;
    for (int cb = 0; cb < nblk; cb += 4) {
        const size_t xb = (size_t)(tok_off + tok) * x_stride
                        + (size_t)(cb << 5) + jj;
        XLS[0 * 128 + tok * 32 + jj] = x[xb + 0];
        XLS[1 * 128 + tok * 32 + jj] = x[xb + 32];
        XLS[2 * 128 + tok * 32 + jj] = x[xb + 64];
        XLS[3 * 128 + tok * 32 + jj] = x[xb + 96];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int sb = 0; sb < 4; ++sb) {
            const int o = wb + (cb + sb) * 32;
            const float sc = ST[wb + (cb + sb) * 32];
            const int off = sb * 32;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            {
                const char16 q0 = as_char16(LO[o]);
                CHUNK4B(q0.s0, q0.s1, q0.s2, q0.s3, 0, off);
                CHUNK4B(q0.s4, q0.s5, q0.s6, q0.s7, 1, off);
                CHUNK4B(q0.s8, q0.s9, q0.sa, q0.sb, 2, off);
                CHUNK4B(q0.sc, q0.sd, q0.se, q0.sf, 3, off);
            }
            {
                const char16 q1 = as_char16(HI[o]);
                CHUNK4B(q1.s0, q1.s1, q1.s2, q1.s3, 4, off);
                CHUNK4B(q1.s4, q1.s5, q1.s6, q1.s7, 5, off);
                CHUNK4B(q1.s8, q1.s9, q1.sa, q1.sb, 6, off);
                CHUNK4B(q1.sc, q1.sd, q1.se, q1.sf, 7, off);
            }
            acc0 = fma(s0, sc, acc0);
            acc1 = fma(s1, sc, acc1);
            acc2 = fma(s2, sc, acc2);
            acc3 = fma(s3, sc, acc3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < rows) {
        const size_t y0 = (size_t)tok_off * rows + gid;
        const size_t y1 = y0 + rows;
        const size_t y2 = y1 + rows;
        const size_t y3 = y2 + rows;
        y[y0] = add_res ? y[y0] + acc0 : acc0;
        y[y1] = add_res ? y[y1] + acc1 : acc1;
        y[y2] = add_res ? y[y2] + acc2 : acc2;
        y[y3] = add_res ? y[y3] + acc3 : acc3;
    }
}

// Eight tokens per weight sweep for batches larger than four. Weight scale
// folding keeps the eight accumulators as the only long-lived per-token state.
#define CHUNK8(QA, QB, QC, QD, C) do { \
    const float4 w = (float4)((float)(QA), (float)(QB), (float)(QC), (float)(QD)) * sc; \
    float4 p; \
    p = XL[(C)];      FMA4T(acc0, w, p); \
    p = XL[8 + (C)];  FMA4T(acc1, w, p); \
    p = XL[16 + (C)]; FMA4T(acc2, w, p); \
    p = XL[24 + (C)]; FMA4T(acc3, w, p); \
    p = XL[32 + (C)]; FMA4T(acc4, w, p); \
    p = XL[40 + (C)]; FMA4T(acc5, w, p); \
    p = XL[48 + (C)]; FMA4T(acc6, w, p); \
    p = XL[56 + (C)]; FMA4T(acc7, w, p); \
} while (0)

__kernel void matmul_q8_t8(__global const uint4 *LO,
                           __global const uint4 *HI,
                           __global const float *ST,
                           __global const float *x,
                           __global float *y,
                           int rows,
                           int nblk,
                           int tok_off,
                           int x_stride,
                           int add_res) {
    const int lid = (int)get_local_id(0);
    const int gid = (int)get_global_id(0);
    const int row = gid < rows ? gid : rows - 1;
    const int lane = row & 31;
    __local float4 XL[64];
    __local float *XLS = (__local float *)XL;
    const int wb = (row >> 5) * nblk * 32 + lane;
    const int so = wb;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const int tok0 = lid >> 5;
    const int jj = lid & 31;
    // Local size 256: eight warps each stage one token.
    for (int cb = 0; cb < nblk; ++cb) {
        const size_t xb = (size_t)(tok_off + tok0) * x_stride
                        + (size_t)(cb << 5) + jj;
        XLS[tok0 * 32 + jj] = x[xb];
        barrier(CLK_LOCAL_MEM_FENCE);
        const int o = wb + cb * 32;
        const float sc = ST[so + cb * 32];
        {
            const char16 q0 = as_char16(LO[o]);
            CHUNK8(q0.s0, q0.s1, q0.s2, q0.s3, 0);
            CHUNK8(q0.s4, q0.s5, q0.s6, q0.s7, 1);
            CHUNK8(q0.s8, q0.s9, q0.sa, q0.sb, 2);
            CHUNK8(q0.sc, q0.sd, q0.se, q0.sf, 3);
        }
        {
            const char16 q1 = as_char16(HI[o]);
            CHUNK8(q1.s0, q1.s1, q1.s2, q1.s3, 4);
            CHUNK8(q1.s4, q1.s5, q1.s6, q1.s7, 5);
            CHUNK8(q1.s8, q1.s9, q1.sa, q1.sb, 6);
            CHUNK8(q1.sc, q1.sd, q1.se, q1.sf, 7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < rows) {
        const size_t y0 = (size_t)tok_off * rows + gid;
        const size_t y1 = y0 + rows, y2 = y1 + rows, y3 = y2 + rows;
        const size_t y4 = y3 + rows, y5 = y4 + rows, y6 = y5 + rows, y7 = y6 + rows;
        y[y0] = add_res ? y[y0] + acc0 : acc0;
        y[y1] = add_res ? y[y1] + acc1 : acc1;
        y[y2] = add_res ? y[y2] + acc2 : acc2;
        y[y3] = add_res ? y[y3] + acc3 : acc3;
        y[y4] = add_res ? y[y4] + acc4 : acc4;
        y[y5] = add_res ? y[y5] + acc5 : acc5;
        y[y6] = add_res ? y[y6] + acc6 : acc6;
        y[y7] = add_res ? y[y7] + acc7 : acc7;
    }
}

// Sixteen tokens per weight sweep for the 16-token benchmark and 13-16 token
// tails. XL is 16 KiB of local memory holding eight 32-value K blocks for all
// sixteen tokens; at local size 512 each of the sixteen warps stages one token
// with two float4 loads/stores, and one barrier pair serves eight K blocks.
#define CHUNK16(QA, QB, QC, QD, C, O) do { \
    const float4 w = (float4)((float)(QA), (float)(QB), (float)(QC), (float)(QD)) * sc; \
    float4 p; \
    p = XL[(O) + (C)];       FMA4T(acc0, w, p); \
    p = XL[(O) + 8 + (C)];   FMA4T(acc1, w, p); \
    p = XL[(O) + 16 + (C)];  FMA4T(acc2, w, p); \
    p = XL[(O) + 24 + (C)];  FMA4T(acc3, w, p); \
    p = XL[(O) + 32 + (C)];  FMA4T(acc4, w, p); \
    p = XL[(O) + 40 + (C)];  FMA4T(acc5, w, p); \
    p = XL[(O) + 48 + (C)];  FMA4T(acc6, w, p); \
    p = XL[(O) + 56 + (C)];  FMA4T(acc7, w, p); \
    p = XL[(O) + 64 + (C)];  FMA4T(acc8, w, p); \
    p = XL[(O) + 72 + (C)];  FMA4T(acc9, w, p); \
    p = XL[(O) + 80 + (C)];  FMA4T(acc10, w, p); \
    p = XL[(O) + 88 + (C)];  FMA4T(acc11, w, p); \
    p = XL[(O) + 96 + (C)];  FMA4T(acc12, w, p); \
    p = XL[(O) + 104 + (C)]; FMA4T(acc13, w, p); \
    p = XL[(O) + 112 + (C)]; FMA4T(acc14, w, p); \
    p = XL[(O) + 120 + (C)]; FMA4T(acc15, w, p); \
} while (0)

#define COMPUTE_BLOCK16(OFF, O) do { \
    const float sc = ST[O]; \
    { \
        const char16 q0 = as_char16(LO[O]); \
        CHUNK16(q0.s0, q0.s1, q0.s2, q0.s3, 0, OFF); \
        CHUNK16(q0.s4, q0.s5, q0.s6, q0.s7, 1, OFF); \
        CHUNK16(q0.s8, q0.s9, q0.sa, q0.sb, 2, OFF); \
        CHUNK16(q0.sc, q0.sd, q0.se, q0.sf, 3, OFF); \
    } \
    { \
        const char16 q1 = as_char16(HI[O]); \
        CHUNK16(q1.s0, q1.s1, q1.s2, q1.s3, 4, OFF); \
        CHUNK16(q1.s4, q1.s5, q1.s6, q1.s7, 5, OFF); \
        CHUNK16(q1.s8, q1.s9, q1.sa, q1.sb, 6, OFF); \
        CHUNK16(q1.sc, q1.sd, q1.se, q1.sf, 7, OFF); \
    } \
} while (0)

__kernel void matmul_q8_t16(__global const uint4 *LO,
                            __global const uint4 *HI,
                            __global const float *ST,
                            __global const float *x,
                            __global float *y,
                            int rows,
                            int nblk,
                            int tok_off,
                            int x_stride,
                            int add_res) {
    const int lid = (int)get_local_id(0);
    const int gid = (int)get_global_id(0);
    const int row = gid < rows ? gid : rows - 1;
    const int lane = row & 31;
    __local float4 XL[1024];
    const __global float4 *x4 =
        (const __global float4 *)(x + (size_t)tok_off * x_stride);
    const int xs4 = x_stride >> 2;
    const int wb = (row >> 5) * nblk * 32 + lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;
    const int warp = lid >> 5;
    const int jj = lid & 31;
    for (int cb = 0; cb < nblk; cb += 8) {
        for (int q = 0; q < 2; ++q) {
            const int f = (q << 5) + jj;
            const int b = f >> 3;
            const int c = f & 7;
            XL[(b * 16 + warp) * 8 + c] =
                x4[(size_t)warp * xs4 + (cb << 3) + f];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        COMPUTE_BLOCK16(0, wb + (cb + 0) * 32);
        COMPUTE_BLOCK16(128, wb + (cb + 1) * 32);
        COMPUTE_BLOCK16(256, wb + (cb + 2) * 32);
        COMPUTE_BLOCK16(384, wb + (cb + 3) * 32);
        COMPUTE_BLOCK16(512, wb + (cb + 4) * 32);
        COMPUTE_BLOCK16(640, wb + (cb + 5) * 32);
        COMPUTE_BLOCK16(768, wb + (cb + 6) * 32);
        COMPUTE_BLOCK16(896, wb + (cb + 7) * 32);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gid < rows) {
        const size_t y0 = (size_t)tok_off * rows + gid;
#define WR16(K, ACC) do { \
        const size_t yy = y0 + (size_t)(K) * rows; \
        y[yy] = add_res ? y[yy] + (ACC) : (ACC); \
    } while (0)
        WR16(0, acc0);   WR16(1, acc1);   WR16(2, acc2);   WR16(3, acc3);
        WR16(4, acc4);   WR16(5, acc5);   WR16(6, acc6);   WR16(7, acc7);
        WR16(8, acc8);   WR16(9, acc9);   WR16(10, acc10); WR16(11, acc11);
        WR16(12, acc12); WR16(13, acc13); WR16(14, acc14); WR16(15, acc15);
#undef WR16
    }
}

// There is no three-token kernel: this driver's shader translator rejects that
// shape outright, whatever it contains. A three-token remainder runs on the
// four-slot kernel with one slack token; 5-7 tokens run on the eight-slot
// kernel and 13-15 on the sixteen-slot kernel, which costs a few per cent of
// ALU and no extra memory traffic.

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
    __global const float4 *x4 = (const __global float4 *)xr;
    __global const float4 *w4 = (const __global float4 *)w;
    __global float4 *o4 = (__global float4 *)(out + (size_t)(out_base + r) * n);
    __local float red[256];
    const int n4 = n >> 2;
    float ss = 0.0f;
    for (int c = lid; c < n4; c += ls) {
        const float4 v = x4[c];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    red[lid] = ss;
    block_reduce(red, lid, ls);
    const float inv = rsqrt(red[0] / (float)n + eps);
    for (int c = lid; c < n4; c += ls) {
        const float4 v = x4[c];
        const float4 wv = w4[c];
        o4[c] = (float4)(v.x * inv * wv.x, v.y * inv * wv.y,
                         v.z * inv * wv.z, v.w * inv * wv.w);
    }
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
    const int lid = (int)get_local_id(0);
    const int ls = (int)get_local_size(0);
    const int per_grp = ls >> 5;
    const int lg = lid >> 5;
    const int lane = lid & 31;
    const int lanes = ls / per_grp;
    const int tot = H + HK;
    const int groups_per_tok = tot / per_grp;
    const int pos = g / groups_per_tok;
    const int idx = (g - pos * groups_per_tok) * per_grp + lg;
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
    __global float4 *p4 = (__global float4 *)p;
    const float4 v = p4[lane];
    red[lg * lanes + lane] = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        float sum = 0.0f;
        for (int c = 0; c < lanes; ++c) sum += red[lg * lanes + c];
        red[lg * lanes] = rsqrt(sum / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = red[lg * lanes];
    const __global float4 *w4 = (const __global float4 *)w;
    const float4 wv = w4[lane];
    p4[lane] = (float4)(v.x * inv * wv.x, v.y * inv * wv.y,
                        v.z * inv * wv.z, v.w * inv * wv.w);
    __local float csn[128];
    const int hstep = D / 2;
    if (lg == 0) {
        for (int r = 0; r < 2; ++r) {
            const int c = lane + r * lanes;
            if (c < hstep) {
                const float freq = pow(theta, -2.0f * (float)c / (float)D);
                const float a = (float)pos * freq;
                csn[2 * c] = cos(a);
                csn[2 * c + 1] = sin(a);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = 0; r < 2; ++r) {
        const int c = lane + r * lanes;
        if (c < hstep) {
            const float cs = csn[2 * c], sn = csn[2 * c + 1];
            const float x0 = p[c], x1 = p[c + hstep];
            p[c] = x0 * cs - x1 * sn;
            p[c + hstep] = x0 * sn + x1 * cs;
        }
    }
}

// Causal attention for a packed group of heads of one token. Each warp
// (32 lanes) owns one head: each lane holds a float4 of the head dimension,
// QK dots reduce across the lanes, and the value accumulation is float4 per
// lane. All warps in a workgroup share the same token so all hit the same
// barrier sequence.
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
    const int lid = (int)get_local_id(0);
    const int ls = (int)get_local_size(0);
    const int per_grp = ls >> 5;
    const int lg = lid >> 5;
    const int lane = lid & 31;
    const int lanes = ls / per_grp;
    const int groups_per_tok = H / per_grp;
    const int i = g / groups_per_tok;
    const int hh = (g - i * groups_per_tok) * per_grp + lg;
    const int kvh = hh / (H / HK);
    const float scale = rsqrt((float)D);
    __local float *sw = scores + lg * n;
    __local float *rw = red + lg * lanes * 17;
    __global const float4 *q4 =
        (const __global float4 *)(qkv + (size_t)i * token_stride + (size_t)hh * D);
    const float4 q = q4[lane];

    // Compute QK partial dots for up to 16 keys, then reduce all keys in
    // parallel (one lane per key). This replaces five barrier rounds per key
    // with two barriers per 16-key chunk.
    for (int jb = 0; jb <= i; jb += 16) {
        const int jend = (jb + 16 <= i + 1) ? jb + 16 : i + 1;
        const int nk = jend - jb;
        for (int jj = 0; jj < nk; ++jj) {
            const int j = jb + jj;
            __global const float *kj = qkv + k_off + (size_t)j * token_stride
                                    + (size_t)kvh * D;
            const __global float4 *k4 = (const __global float4 *)kj;
            const float4 kv = k4[lane];
            rw[lane * 17 + jj] = q.x * kv.x + q.y * kv.y
                               + q.z * kv.z + q.w * kv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < nk) {
            float sum = 0.0f;
            for (int l = 0; l < lanes; ++l) sum += rw[l * 17 + lane];
            sw[jb + lane] = sum * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        float mx = -1e30f;
        for (int j = 0; j <= i; ++j) mx = fmax(mx, sw[j]);
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float e = exp(sw[j] - mx);
            sw[j] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j <= i; ++j) sw[j] *= inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 acc = (float4)0;
    for (int j = 0; j <= i; ++j) {
        __global const float *vj = qkv + v_off + (size_t)j * token_stride
                                + (size_t)kvh * D;
        const __global float4 *v4 = (const __global float4 *)vj;
        const float4 vv = v4[lane];
        const float w = sw[j];
        acc.x = fma(vv.x, w, acc.x);
        acc.y = fma(vv.y, w, acc.y);
        acc.z = fma(vv.z, w, acc.z);
        acc.w = fma(vv.w, w, acc.w);
    }
    __global float4 *o4 =
        (__global float4 *)(out + ((size_t)i * H + hh) * D);
    o4[lane] = acc;
}

// Tiled causal attention for long sequences. One workgroup has 16 warps
// (512 threads): warp w owns query token tile*16+w, and each warp handles both
// query heads of one GQA pair so the shared 8-key K/V tile serves 32
// query-heads. Online softmax keeps two float4 output accumulators per lane.
// K/V are stored transposed as four scalar planes for conflict-free shared
// loads; the running max lives in shared memory so exp lanes compute it
// without an extra barrier.
__kernel void attention_tiled(__global const float *qkv,
                                  __global float *out,
                                  int n, int H, int HK, int D,
                                  int token_stride, int k_off, int v_off) {
    const int BK = 8;
    const int BQ = 16;
    const int g = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int warp = lid >> 5;
    const int lane = lid & 31;
    const int tile = g / HK;
    const int kvh = g - tile * HK;
    const int i = tile * BQ + warp;
    const int hhA = kvh * (H / HK);
    const int hhB = hhA + 1;
    const float scale = rsqrt((float)D);
    __local float Kt[4 * BK * 32];
    __local float Vt[4 * BK * 32];
    __local float red[BQ * 2 * 32 * 9];
    __local float sw[BQ * 2 * 11];
    __local float part[BQ * 32];
    __local float *rwA = red + (warp * 2) * 32 * 9;
    __local float *rwB = red + (warp * 2 + 1) * 32 * 9;
    __local float *swA = sw + (warp * 2) * 11;
    __local float *swB = sw + (warp * 2 + 1) * 11;
    __local float *pw = part + warp * 32;
    float4 qA = (float4)0, qB = (float4)0;
    if (i < n) {
        const __global float4 *qa4 =
            (const __global float4 *)(qkv + (size_t)i * token_stride + (size_t)hhA * D);
        const __global float4 *qb4 =
            (const __global float4 *)(qkv + (size_t)i * token_stride + (size_t)hhB * D);
        qA = qa4[lane];
        qB = qb4[lane];
    }
    float4 accA = (float4)0, accB = (float4)0;
    float sA = 0.0f, sB = 0.0f;
    if (i < n && lane == 0) { swA[9] = -1e30f; swB[9] = -1e30f; }
    const int max_i = (tile * BQ + BQ - 1 < n) ? tile * BQ + BQ - 1 : n - 1;
    for (int jb = 0; jb <= max_i; jb += BK) {
        if (lid < 256) {
            const int jj = lid >> 5;
            const int l = lid & 31;
            const int j = jb + jj;
            float4 kv = (float4)0;
            if (j < n) {
                const __global float4 *k4 = (const __global float4 *)
                    (qkv + k_off + (size_t)j * token_stride + (size_t)kvh * D);
                kv = k4[l];
            }
            const int kbase = jj * 32 + l;
            Kt[kbase] = kv.x;
            Kt[BK * 32 + kbase] = kv.y;
            Kt[2 * BK * 32 + kbase] = kv.z;
            Kt[3 * BK * 32 + kbase] = kv.w;
        } else {
            const int t = lid - 256;
            const int jj = t >> 5;
            const int l = t & 31;
            const int j = jb + jj;
            float4 vv = (float4)0;
            if (j < n) {
                const __global float4 *v4 = (const __global float4 *)
                    (qkv + v_off + (size_t)j * token_stride + (size_t)kvh * D);
                vv = v4[l];
            }
            const int vbase = jj * 32 + l;
            Vt[vbase] = vv.x;
            Vt[BK * 32 + vbase] = vv.y;
            Vt[2 * BK * 32 + vbase] = vv.z;
            Vt[3 * BK * 32 + vbase] = vv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < n) {
            for (int jj = 0; jj < BK; ++jj) {
                const int kb = jj * 32 + lane;
                const float kx = Kt[kb], ky = Kt[BK * 32 + kb], kz = Kt[2 * BK * 32 + kb], kw = Kt[3 * BK * 32 + kb];
                rwA[lane * 9 + jj] = qA.x * kx + qA.y * ky + qA.z * kz + qA.w * kw;
                rwB[lane * 9 + jj] = qB.x * kx + qB.y * ky + qB.z * kz + qB.w * kw;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < n) {
            const int head = lane >> 4;
            const int key = (lane >> 1) & 7;
            const int grp = lane & 1;
            __local float *rw = head ? rwB : rwA;
            float sum = 0.0f;
            for (int l = 0; l < 16; ++l) sum += rw[(grp * 16 + l) * 9 + key];
            pw[lane] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < n && lane < 16) {
            const int head = lane >> 3;
            const int key = lane & 7;
            const int j = jb + key;
            float sum = pw[head * 16 + key * 2] + pw[head * 16 + key * 2 + 1];
            const float sc = (j <= i) ? sum * scale : -1e30f;
            if (head == 0) swA[key] = sc;
            else swB[key] = sc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < n && (lane <= 8 || (lane >= 16 && lane <= 24))) {
            const int isB = lane >= 16;
            const int idx = isB ? lane - 16 : lane;
            __local float *swp = isB ? swB : swA;
            const float oldm = swp[9];
            float mx = oldm;
            for (int jj = 0; jj < BK; ++jj) mx = fmax(mx, swp[jj]);
            const float x = (idx < BK) ? (swp[idx] - mx) : (oldm - mx);
            const float e = exp(x);
            if (idx < BK) swp[idx] = e; else swp[BK] = e;
            if (idx == 0) swp[10] = mx;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < n && lane == 0) {
            const float alphaA = swA[BK];
            float sumA = 0.0f;
            for (int jj = 0; jj < BK; ++jj) sumA += swA[jj];
            sA = sA * alphaA + sumA;
            swA[9] = swA[10];
            const float alphaB = swB[BK];
            float sumB = 0.0f;
            for (int jj = 0; jj < BK; ++jj) sumB += swB[jj];
            sB = sB * alphaB + sumB;
            swB[9] = swB[10];
        }
        if (i < n) {
            const float alphaA = swA[BK], alphaB = swB[BK];
            accA.x *= alphaA; accA.y *= alphaA; accA.z *= alphaA; accA.w *= alphaA;
            accB.x *= alphaB; accB.y *= alphaB; accB.z *= alphaB; accB.w *= alphaB;
            for (int jj = 0; jj < BK; ++jj) {
                const float wA = swA[jj], wB = swB[jj];
                const int vb = jj * 32 + lane;
                const float vx = Vt[vb], vy = Vt[BK * 32 + vb], vz = Vt[2 * BK * 32 + vb], vw = Vt[3 * BK * 32 + vb];
                accA.x = fma(vx, wA, accA.x); accA.y = fma(vy, wA, accA.y);
                accA.z = fma(vz, wA, accA.z); accA.w = fma(vw, wA, accA.w);
                accB.x = fma(vx, wB, accB.x); accB.y = fma(vy, wB, accB.y);
                accB.z = fma(vz, wB, accB.z); accB.w = fma(vw, wB, accB.w);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < n && lane == 0) { swA[BK] = 1.0f / sA; swB[BK] = 1.0f / sB; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i < n) {
        const float invA = swA[BK], invB = swB[BK];
        __global float4 *oA = (__global float4 *)(out + ((size_t)i * H + hhA) * D);
        __global float4 *oB = (__global float4 *)(out + ((size_t)i * H + hhB) * D);
        oA[lane] = (float4)(accA.x * invA, accA.y * invA, accA.z * invA, accA.w * invA);
        oB[lane] = (float4)(accB.x * invB, accB.y * invB, accB.z * invB, accB.w * invB);
    }
}
// gate = silu(gate) * up, in place on the combined [gate | up] per-token slice.
__kernel void swiglu(__global float *gu, int n, int ff) {
    const int ff4 = ff >> 2;
    const int total = n * ff4;
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    const int t = i / ff4;
    const int c = i - t * ff4;
    __global float4 *b4 =
        (__global float4 *)(gu + (size_t)t * 2 * (size_t)ff);
    const float4 g = b4[c];
    const float4 u = b4[ff4 + c];
    b4[c] = (float4)((g.x / (1.0f + exp(-g.x))) * u.x,
                     (g.y / (1.0f + exp(-g.y))) * u.y,
                     (g.z / (1.0f + exp(-g.z))) * u.z,
                     (g.w / (1.0f + exp(-g.w))) * u.w);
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
