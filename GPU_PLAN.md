# GPU speed plan: 10x on the GeForce GT 635M

This document records the measured state, the research findings, the proposed
changes, and the order to try them. The target is a 10x faster GPU forward pass
on the Fermi card, with no CPU compute engine.

## Resume state (2026-12-16)

- Last verified commit: latest on `main` (pushed). See `git log -1`.
- GPU verified: yes. The fused build on the card (NVC1) matches the CPU path at
  2, 3, 5, 7, 9, 10, 16 and 17 tokens within 2e-6; all matmul paths (t1, t2,
  t4) are covered.
- Best warm timings (non-verbose, split LO/HI scopes + T4 four-block staging
  + T8/T16 local256 + packed-head attention/QK-norm with shared RoPE table
  + float4 RMSNorm/SwiGLU + GQA tiled attention for n>=32):
  1 token 140.3 ms; 3 tokens 198.6 ms; 5 tokens 318.9 ms; 13 tokens 579.9 ms;
  16 tokens 550.1 ms; 17 tokens 680.5 ms; 32 tokens 1089.7 ms; 1024 tokens
  49.16 s (20.8 tok/s). CPU: 1.30 s (3 tokens), 6.84 s (16 tokens). Baseline
  before vector/chunk work: 3 tokens 821 ms, 16 tokens 3337 ms (now 4.1x
  faster at 3 tokens, 6.1x at 16 tokens). 1024-token baseline before tiled
  attention was 269.4 s; now 5.5x faster.
- Correctness: matches CPU within 2e-6 across tested token counts (1, 2, 3, 5,
  7, 9, 12, 13, 16, 17, 32). Current fingerprints: 1 -0.117136, 3 0.045633,
  5 -0.077821 (CPU -0.077822, 1e-6), 12 0.057992 (CPU 0.057993, 1e-6),
  16 0.041175 (CPU 0.041173, 2e-6), 17 0.066217 (CPU 0.066216, 1e-6),
  32 0.149735 (CPU 0.149734, 1e-6), 1024 0.165392 (old tiled 0.165390).
  All matmul paths t1/t2/t4/t8/t16 are covered.
- Blocker: `/sys/kernel/debug/dri` is root-only, so the clock state needs the
  user. Main wall at 1024 tokens: matmul 32.20 s (65% of verbose 58.9 s;
  non-verbose total 49.2 s), attention 14.37 s (29%), qk_norm_rope 0.66 s,
  swiglu 0.17 s, rmsnorm 0.07 s. Matmul shared activation reads and
  register-limited occupancy remain the largest part; attention shared K/V
  loads, barriers and reduction/softmax loops remain. Program build is now
  ~0.48 s (up from ~30 ms) because the T16 kernel unrolls eight K blocks.
- Rejected: 2-way split-K; T16 multi-block staging (2/4 blocks per barrier);
  T4 local256; T8 four-block staging; T16 local512; QK-norm at local32 alone
  (28.7 ms); 8-head attention/QK packing; two-row-per-lane T8 (wg 512,
  no speedup per sweep, slower than T16 for 16 tokens); GQA tiled attention
  with BK4 (56.0 ms at n=256 vs 42.8 ms with BK8); attention score-on-the-fly
  without the score barrier (42.7 ms vs 38.4 ms); attention K/V register
  prefetch (41.3 ms vs 37.3 ms); T16 p16v staging (mixed, ~1% overall);
  T16 loop-compute variant (wg 576, slower than unrolled p8v).
- Next experiments: (1) pstate/clock check with user help (bead 8eg);
  (2) matmul register cuts for more occupancy / further staging work;
  (3) attention reduction layout/vector loads; (4) 4-bit weights if bandwidth
  stays the wall. See Experiment log and bead qsx.

## Experiment log (2026-12-16, ongoing)

Standalone microbenchmark lives in `/tmp/qemb-exp/` on the Mac and the laptop
(not in git). Device reports 2 SMs, max_clock 512 MHz (but FMA probe reaches
~78 GMAC/s, matching ~0.81 GHz x 96 lanes; treat the reported clock as wrong).

Measured ceilings on the card:

- `fma_peak`: ~78 GMAC/s.
- Linear 64 MB stream: ~9.0 GB/s.
- Same tiled-weight stream pattern (LO+HI+SCALE) on 70 MB: ~9.8 GB/s.
- Current `gemm_t4_local` (uint8 vload + scalar local): 0.62 GB/s weights,
  2.2 GMAC/s at large size. On model shapes: 0.54-0.58 GB/s.

What did NOT help:

- Scalar magic-number int8->float conversion: 5% slower than I2F.
- `float2` local loads: ~2% faster only.
- Persistent/const activation pointer (`__constant`): 3-4x slower.
- Removing barriers (`gemm_t4_nobar`): only ~10% faster.
- Local size 32: ~25% slower; local 64 was ~2% faster than 128; 256/512 worse.
- Row blocking with 2 rows/lane (T1R2, T2R2), even with vector loads: 2-3x
  slower than the 1-row versions. Cause not proven; suspect register pressure
  or scheduling. Do not retry until NIR/occupancy can explain it.
- Global activation reads per lane (`gemm_t4_global`): 4x slower.
- Earlier dynamic double-buffer local slots: 2x slower (already reverted).

Key finding from NIR (`RUSTICL_DEBUG=nir`, cache disabled):

- `vload16` on `uchar*` gives 16 separate 8-bit global loads, not one 128-bit
  load. The model's matmul kernels therefore issue 32 byte loads per 32-weight
  block per lane.
- `vload4` on local `float*` gives 4 separate 32-bit shared loads; the t4
  kernel issues 128 scalar `load_shared` per block per lane.
- Pointer dereference with an aligned vector type fixes this:
  `uint4` / `float4` loads become one `32x4` (128-bit) load. A direct
  `uchar16*` cast becomes `8x16` but still runs slowly (~half the speed of
  uint4), so use `uint4` plus `as_char16`.
- Confirmed with probe kernel: `uint4`/`float4` deref ~6.2 GB/s, `uchar16`
  vload ~2.2 GB/s, `uchar16` deref ~4.3 GB/s.

Vector-load GEMM prototypes (same math, uint4 weight loads, float4 shared
reads, float4 global reads for t1):

| kernel | gu 6144x1024 old -> new | big 61440x1024 old -> new |
|---|---|---|
| t1 | 6.63 -> 3.11 ms | 55.5 -> 20.8 ms |
| t2 | 8.54 -> 4.91 ms | 76.9 -> 39.0 ms |
| t4 | 13.0 -> 8.22 ms (L64 8.02) | 114.6 -> 72.7 ms (L64 70.0) |

Still ~2-3x slower than the pure weight stream, so more work remains. Next:
apply vector loads to `src/ocl/qemb.cl`, verify correctness and timings on the
card, then inspect NIR again and test remaining ideas (activation-load cost,
split-K for 1024-row matrices, larger token chunks, weight-layout tweaks).

Applied aligned `uint4`/`float4` loads to `src/ocl/qemb.cl` (commit after
4389eb7). Correctness on card vs CPU: fingerprints match for 1, 2, 3, 16 and 17
tokens (last digit). Warm non-verbose timings (second call in the process, so
one-time Engine load ~1.0 s is excluded):

| input | before vector loads | after vector loads |
|---|---|---|
| 1 token | 545 ms | 197 ms |
| 2 tokens | 635 ms | 365 ms |
| 3 tokens | 821 ms | 555 ms (554.6, 554.6, 556.3, 558.7) |
| 4 tokens | - | 559 ms |
| 16 tokens | 3337 ms | 2240 ms |
| 17 tokens | 3871 ms | ~2420 ms (first call 3479 incl. load) |

Note: the first call in a process includes Engine creation (pack+upload ~1.0 s),
so use the second call in the same process for warm timing. Verbose stage
profile (3 tokens): matmul 514.6 ms, attention 18.7, qk_norm_rope 5.4, rmsnorm
4.5, swiglu 2.2, embed 0.3, l2 0.1. Matmuls are still ~94% of time.

Chunk-ordered prototype (`gemm_t4_chunk`): process one 4-weight chunk at a time
so only 4 converted weights are live, keep 4 scalar per-token accumulators and
4 temporary block sums, use `fma()` chains, and use 32-bit indices. NIR is clean
(2x 128-bit weight loads, 32x `LDS.128`, 32 `i2f32`, 132 `ffma`, 8 unpack).
Prototype timings:

- gu 6144x1024: 8.28 -> 4.25 ms (1.67 GB/s, 5.9 GMAC/s)
- qkv 4096x1024: 6.00 -> 3.21 ms
- down 1024x3072: 4.69 -> 2.39 ms
- o 1024x2048: 1.79 ms
- big 61440x1024: 72.8 -> 31.6 ms (2.24 GB/s, 7.95 GMAC/s)

Negative results from this round:

- Split-K over the 4 warps of a work group (more parallelism for 1024-row
  matrices): worse for gu/qkv/down (5.42 vs 4.18 ms, 3.04 vs 2.89 ms) and only
  o improved slightly (2.08 vs 2.27 ms). Not adopting.
- Chunk kernel with 2 rows per lane to halve shared loads: still slower
  (gu 6.29 vs 4.25 ms; big 52.8 vs 31.6 ms), likely register pressure.
- Chunk kernel local size 128 is best; 64/256 slower.

Next: ablate the shared activation loads (no-load, global-float4, float2
variants) to see the remaining bottleneck, then integrate the chunk kernel into
`src/ocl/qemb.cl` and re-verify.

## Host access

- LAN address of the laptop (hostname `darksloth`): **`10.0.0.189`**, user
  **`jared`**. Router DNS at `10.0.0.1` resolves the name
  (`dig @10.0.0.1 darksloth +short`); `10.0.0.181` (`darksloth-7`) shares the
  same SSH host key. The Mac is `10.0.0.171`.
- Tailscale address `100.68.46.55` works only when Tailscale is up on the
  laptop; use the LAN address when it is not.
- SSH key: Mac `~/.ssh/id_ed25519`. If the key is rejected, install it once
  with the password:
  `cat ~/.ssh/id_ed25519.pub | ssh jared@10.0.0.189 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'`.
- Source copy: `~/qemb-src` on the laptop. Model:
  `~/qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf`. Sync from the Mac with
  `rsync -az src CMakeLists.txt jared@10.0.0.189:~/qemb-src/`, build with
  `ssh jared@10.0.0.189 'cd ~/qemb-src && cmake --build build -j'`, and run
  with `RUSTICL_ENABLE=nouveau ./build/qemb-ocl <model> "text"`.
- Clock state: `/sys/kernel/debug/dri/0/pstate` (may need root).

## Baseline (verified on the card)

Measured on `darksloth` (GT 635M, NVC1) with `RUSTICL_ENABLE=nouveau`, warm
non-verbose, after the fused-kernel pass and after reverting the local
double-buffer experiment:

| input | GPU forward (warm) | CPU reference |
|---|---|---|
| "hello world" (3 tokens) | 0.82 s (818.7, 820.7, 823.9 ms) | 1.30 s |
| 16-token input | 3.34 s (3332.4, 3341.6 ms) | 6.84 s |

17-token input: 3.87 s GPU, 7.28 s CPU. First call in a process adds the
one-time load: program build ~30 ms + pack+upload ~1.0 s. The pre-fusion build
measured 0.83 s for 3 tokens and 3.87 s for 17 tokens, so the fusion pass gained
about 1-2%.

The earlier table (0.87 s / 2.13 s) was from before this pass, and the 2.13 s
point could not be reproduced with either the pre-fusion or the fused build.

Correctness: the fused GPU path matches the CPU path on the card at 2, 3, 5, 7,
9, 10, 16 and 17 tokens (all matmul paths t1, t2, t4); fingerprints differ by at
most 2e-6 (last-digit rounding). The CPU path matches HuggingFace transformers
Q8_0 at 1e-6.

Weight sweep: 440.4M layer weights. At Q8_0 (1.0625 B/weight) 468 MB; the
repacked layout (`LO` 16 B + `HI` 16 B + fp32 scale 4 B per 32 weights =
1.125 B/weight) is **495 MB** per sweep.

## What the timings say

Verbose stage profile on the card for the fused build, 3 tokens (device times):

- `matmul_q8`: 785.1 ms
- `attention`: 18.5 ms
- `qk_norm_rope`: 5.5 ms
- `rmsnorm`: 4.2 ms
- `swiglu`: 2.3 ms
- `embed_q8`: 0.3 ms
- `l2norm`: 0.1 ms
- sum ~816 ms; warm wall ~821 ms, so all launch gaps are only ~5 ms.

Pre-fusion verbose was nearly identical: matmul 783 ms, non-matmul ~31 ms,
warm wall 827-837 ms. The old guess of ~0.45 s per call of launch gap was wrong;
it came from the unreproducible 16-token point. Real cost per weight sweep is
~0.78-0.83 s: 16 tokens = 4 chunks of 4 tokens = 3.34 s; 17 tokens = 4 chunks
plus one t1 chunk = 3.87 s.

So there is one wall: **GEMM throughput**. Effective weight rate is
495 MB / 0.83 s ≈ 0.6 GB/s, versus ~16 GB/s pure stream and ~31 GMAC/s
register compute. Three tokens do 1.32 GMAC in 785 ms = 1.7 GMAC/s. Non-matmul
kernels are ~4% of forward time. Launch fusion and a persistent megakernel can
save only a few ms, not 10x.

Corrected 10x targets: **82 ms** for 3 tokens and **334 ms** for 16 tokens
(from 0.82 s and 3.34 s). 16 tokens is 7.04 GMAC; at 31 GMAC/s that is 227 ms
of FMA alone, so 10x needs a much higher effective rate (clock and/or issue
mix) and may also need fewer weight bytes.

## Research findings

### Fermi GF108 hardware

- GF108: 2 SMs x 48 FP32 cores = 96 cores, 32K 32-bit registers per SM,
  63 registers/thread max, 48 resident warps (1536 threads) per SM, 48 KB
  shared per block, 32 banks x 4 bytes. CC 2.1 adds 8 SFUs per SM.

### Per-SM throughput and kernel design

- Per SM per clock (CUDA 5.0 guide, Table 2, CC 2.1 column):
  - FP32 add/mul/FMA: **48 lanes**
  - INT32 add/logical/compare: 48 lanes
  - INT32 multiply/multiply-add (IMAD): **16 lanes**
  - INT32 shift and all type conversions (I2F/F2F/F2I): **16 lanes**
  - SFU: 8 lanes
  - LD/ST: 16 32-bit addresses per clock (a warp `LDG.128` is split into four
    quarter-warp requests; derived ~8 shader clocks per warp `LDG.128`)
- Shared memory: 128-bit loads normally get a 2-way bank conflict and only
  ~2 thread-instructions/clk/SM; `LDS.64` is friendlier on Fermi (Lai &
  Seznec). NVIDIA's fixed compute cache split on nvc0 gives **48 KB shared +
  only 16 KB L1**, so L1 broadcast of activations is weak.
- No `dp4a` (sm_61+), no packed int8 dot (SASS has `PRMT`, `IMAD`, `I2F`, no
  `IDP`), no FP16 arithmetic (conversion only), no warp shuffle (sm_30+).
  `cl_khr_fp16` and `cl_khr_integer_dot_product` are not exposed on nvc0.
  W8A8 integer activation quantization is not a viable path.
- Peak FP32 at the common 660/1320 MHz clock is 253 GFLOPS (63.5 GFMA/s).
  The measured 31 GMAC/s from registers is only ~49% of this even before
  considering loop overhead.

### Clocks and reclocking

- Upstream nouveau has **no automatic reclocking** for Fermi (engine reclocking
  "mostly", memory "WIP", automatic "TODO"). Cards often stay at a low pstate
  (for example `07` at ~202/405 MHz) while a high state (`0f`, ~672/1344 MHz)
  exists. This is checked via `/sys/kernel/debug/dri/0/pstate`; switching
  needs root and may return "Function not implemented" on some boards.
- `xnderv/nouveau-fix` reports working GF108 core and memory reclocking.
- A 31 GMAC/s register result is consistent with a low-clock pstate. Check
  this before tuning kernels further.
- Note the GT 635M name covers 96-core GF108 and 144-core GF116 variants at 475
  or 660 MHz; our measured device reports 96 cores (NVC1 = GF108).

### rusticl + nouveau compute path

- rusticl exposes nouveau via `RUSTICL_ENABLE=nouveau`. Fermi uses Mesa's
  `nv50_ir` compiler. The rusticl lead described the nouveau compiler as "in a
  sorry state"; there is no occupancy-aware register allocator and no
  `maxrregcount` equivalent. Register pressure must be controlled in source.
- Kernel launch on nvc0 runs full compute state validation, constant-buffer
  argument upload, state re-invalidation, and a push-buffer kick per launch.
  rusticl has no command buffers, no device-side enqueue, and no grid barrier
  extension. Kernel latency is rusticl's weakest benchmark area.
- Useful diagnostics: `RUSTICL_DEBUG=nir,program,perf,no_variants` (disable the
  shader cache with `MESA_SHADER_CACHE_DISABLE=true` when dumping NIR).
  `NV50_PROG_DEBUG=1,2,4` and `NV50_PROG_OPTIMIZE` only work in a debug build
  (`NDEBUG` off).
- `cl_khr_global_int32_base_atomics` and extended atomics are available.
  A persistent kernel can hand-roll a grid barrier only if every work-group is
  resident; anything else risks deadlock.

### GEMM/GEMV kernel lessons

- Row-per-lane with coalesced 128-bit weight loads is the right base. llama.cpp's
  Adreno GEMV uses row tiles with 64 lanes, `uint4` loads, a 4-way K split, and
  one barrier per launch (not per K-block).
- Avoid per-block barriers and local-memory staging in the K loop. In ablations,
  removing local windows and barriers raised effective bandwidth from 44 to
  67 GB/s; bank conflicts cost 66 to 55 GB/s.
- Reuse of the activation block across multiple output rows is worth more than
  reuse across K. Multiple rows per lane amortize activation loads. Split-K
  helps only when the output matrix is too small to fill the machine (for us,
  k/v with 1024 rows = 32 warps total = 16 warps/SM visible).
- Per-lane instruction mix matters on Fermi: I2F conversion is a 1/3-rate pipe,
  so with 4 tokens the 32 conversions per block cost 75% as much as the 128
  FMAs. Activation loads are 8 vector loads per 32 weights per token. Row
  blocking cuts activation loads per weight byte by the row factor.
- Kernel fusion helps because tiny GEMVs and elementwise ops are launch-bound.
  Known wins: fuse QKV projections into one matrix; fuse gate+up and SwiGLU;
  fuse residual add into projection epilogues; fuse per-head QK-norm+RoPE into
  one launch. Known losers to measure carefully: folding RMSNorm into a matmul
  (recomputes the norm per work-group) and folding SwiGLU into the down matmul.
- OpenCL 1.1 has no cross-work-group barrier. A persistent mega-kernel can use
  a sense-reversing 32-bit atomic counter with `mem_fence`, but it must launch
  no more work-groups than fit resident on the 2 SMs.

### Quantization quality and cost

- Q8_0 is near-lossless for Qwen3-Embedding-0.6B (mean cosine ~0.9993 vs f16).
  Q6_K ~0.997, Q5_K_M mean ~0.991 / min ~0.978, Q4_K_M mean ~0.975 /
  min ~0.943. Q4 preserves retrieval nDCG in some tests but changes vector
  geometry.
- Q4_0-style unpack adds shift/mask work on Fermi's 1/3-rate shift pipe and
  doubles conversion work relative to bytes saved. On a modern GPU Q4_K_M was
  only 17% faster than Q8_0 despite 38% fewer bytes. On Fermi, 4-bit can even
  lose if the kernel is ALU-bound. Defer 4-bit until the Q8 kernel is clean.
- At 4-bit, mixed precision (8-bit attention or high-precision token embeddings)
  showed no measurable gain for this model; at 3-bit, FFN needs more bits than
  attention. Norms stay fp32 in GGUF already. `token_embd` is tied to the output
  head and ~26% of parameters; it is only touched for the actual input tokens,
  not swept per layer.

### CPU (deferred)

Kept for later per instruction. Notes for the future: i7-3632QM is 4C/8T at
~2.9 GHz all-core, AVX + F16C, no AVX2/FMA (so int8 SIMD stays 128-bit SSE).
SSE `pmaddubsw`/`pmaddwd` int8 dot has a 8 MAC/cycle/core ceiling (~93 GMAC/s
peak at 2.9 GHz); llama.cpp AVX1-only builds measured ~17 GMAC/s and ~8-10 GB/s
on similar Ivy Bridge parts. Current CPU reference runs at ~1 GMAC/s (1.34 s for
3 tokens). No CPU engine is being added in this pass.

## Proposed solution, in order

### P0: verify the clock

`/sys/kernel/debug/dri` is root-only, so `jared` cannot read pstate. Ask the
user to run `cat /sys/kernel/debug/dri/0/pstate` and, if it shows a low state,
try writing the high state (such as `0f`) to that file, or test `nouveau-fix`
for GF108. Re-measure. This can be a free 2-3x and changes every later number.

### P1: measure before deeper kernel work

Done: verbose profile shows matmul 785 ms and all other kernels ~31 ms of a
0.82 s warm call; launch gaps are ~5 ms. Remaining:

1. Microbenchmark ladder with the current weight layout: weights-only load ->
   load + convert -> load + convert + FMA (1 token and 4 tokens), with and
   without local x staging, with and without barriers, with 1/2/4 rows per lane.
2. Dump NIR (`RUSTICL_DEBUG=nir` with cache disabled) and check that `vload16`
   becomes `LDG.128` and that there are no local-memory spills. Expect low
   register counts because the compiler has no occupancy cap.
3. Measure one 4-token matmul alone to confirm the ~0.6 GB/s effective weight
   rate and test row-blocked / split-K variants.

### P2: cut launches and fixed per-call cost (done; small gain)

Implemented, built on the laptop, and verified on the card:

- Cache activation buffers and reuse a token buffer via `clEnqueueWriteBuffer`.
- Concatenate Q, K, V weights into one 4096-row matrix and one matmul launch;
  output is a single per-token 4096-wide slice `[q | k | v]`.
- Fuse QK RMSNorm + RoPE into one kernel (`qk_norm_rope`).
- Concatenate gate and up into one 6144-row matrix; SwiGLU runs in place on the
  combined buffer, writing the gate half.
- Fold residual add into the O and down projection epilogues (`add_res` flag).
- Keep the fixed local activation buffer with two barriers per block.
  Alternating two local slots to drop a barrier made matmuls exactly 2x slower
  on this driver (matmul device time 785 -> 1562 ms for 3 tokens) with identical
  output; it was reverted. Do not retry runtime local offsets without checking
  the generated code.

Launch count: 9 per layer per chunk (255 per 3-token call, 591 per 16-token
call), down from 423/1011. Measured gain: 3 tokens 827-837 ms -> 819-824 ms;
17 tokens 3876 ms -> 3867-3871 ms (about 1-2%). Since launch gaps are only
~5 ms total, a persistent megakernel is not a 10x lever; keep it low priority.

### P3: rewrite the GEMM inner loop for Fermi issue rates (main lever)

Current effective rates: 0.6 GB/s of weights and 1.7 GMAC/s for 3 tokens.
Target 10x means ~6 GB/s while dotting and ~16 GMAC/s, or fewer weight bytes.

- Row blocking: 2-4 output rows per lane so each block of activations loads
  once and feeds multiple rows. Keep registers under ~40/thread to preserve
  occupancy (32K regs/SM).
- No per-block barriers or local staging in the K loop. If activations are
  staged, stage only a small chunk or read from global/L1 with row blocking.
  (Keep the local buffer static if staging is used; see P2 regression note.)
- Split-K for small-row matrices (k/v: 1024 rows) via a second partial-sum
  reduce, to raise resident warps from 16/SM toward 48/SM. Use local reduction
  with one barrier per launch.
- 8-token weight sweep for long inputs and batches (halves sweeps for 16 tokens
  versus 4-token chunks); watch register pressure.
- Reduce conversion cost: keep 4 tokens (or 8) per weight load so I2F is
  amortized; consider the magic-constant int8->float trick only if IR shows I2F
  dominating; avoid int8xint8 dot emulation (IMAD and shifts are 1/3 rate).
- Check generated code with NIR dumps; verify vector loads and no spills.

### P4: quantization, only after P2/P3

- Keep Q8_0. Try fp16 scales (36 -> 34 bytes per block, saves ~5.6% weight
  traffic).
- If bandwidth is still the wall after P3, test 4-bit only on FFN with planar
  nibble layout (low nibbles contiguous, then high nibbles) and precomputed
  scales outside the inner loop. Re-check embedding fidelity before using it.

### P5: CPU engine (deferred, not in this pass)

Hand-written SSE/AVX Q8_0 kernel and possible row-split GPU+CPU concurrency.
Do not start until the GPU plan is measured.

## Implementation log

- 2026-12-16: wrote this plan. Implemented P2 launch fusions and buffer reuse in
  `src/ocl/backend_ocl.cpp` and `src/ocl/qemb.cl`: cached activation/token
  buffers, combined QKV matrix, combined gate+up matrix with in-place SwiGLU,
  fused QK-norm+RoPE, residual-add epilogue flag on the GEMMs, and x row stride
  for the combined buffers. A double-buffered local slot experiment was written
  at the same time and reverted after testing (see below).
- 2026-12-16: synced to `darksloth`, built, and verified the fused build on the
  card (NVC1). Correctness vs CPU (`qemb`) at 2, 3, 5, 7, 9, 10, 16 and 17
  tokens (t1, t2, t4 paths): fingerprints agree to <= 2e-6. Warm non-verbose
  timings: 3 tokens 0.82 s (818.7 / 820.7 / 823.9 ms), 16 tokens 3.34 s
  (3332.4 / 3341.6 ms), 17 tokens 3.87 s. CPU: 1.30 s, 6.84 s, 7.28 s. Verbose
  profile (3 tokens): matmul 785.1 ms, attention 18.5 ms, qk_norm_rope 5.5 ms,
  rmsnorm 4.2 ms, swiglu 2.3 ms, embed_q8 0.3 ms, l2norm 0.1 ms; launch gaps
  ~5 ms. Pre-fusion build: 3 tokens 0.83 s, 17 tokens 3.87 s. The old
  0.87 s / 2.13 s table was wrong at 16 tokens and was replaced.
- 2026-12-16: regression found and fixed. Alternating two local activation slots
  in the multi-token matmul (single barrier per block, runtime `xlo` local
  offset) made matmul device time 785 -> 1562 ms (2x slower) with identical
  outputs. Restoring the static single local buffer and two barriers returned it
  to 785 ms. The old launch-gap estimate (0.45 s fixed per call) was wrong and
  is removed; real matmul throughput (~0.6 GB/s effective weight rate) is the
  whole wall.

Ablation of the chunk kernel (`gemm_t4_chunk`) on the card:

- `gemm_t4_chunk_nolds` (no shared staging/loads/barriers, weights still
  loaded/converted, 4 tokens): big 61440x1024 31.62 -> 10.36 ms (6.83 GB/s,
  24.3 GMAC/s); gu 4.30 -> 1.80 ms; qkv 3.34 -> 1.66 ms; down 2.91 -> 1.60 ms;
  o 1.75 -> 1.00 ms. Pure stream is 7.97 ms on big, so the non-shared part is
  already close to memory floor; shared activation path accounts for ~21 ms of
  31.6 ms (about two thirds).
- `gemm_t4_chunk_sv` (volatile scalar shared loads; NIR has 128x 32-bit
  `load_shared` instead of 32x 128-bit): same speed (big 31.66 ms). Uniform
  scalar shared loads do not broadcast faster on this driver/hardware path; the
  shared cost is bytes/transactions, not vector width.
- `gemm_t4_chunk_global` (float4 activation loads straight from global):
  much worse (big 52.38 ms, gu 6.46 ms, down 3.14 ms).

Integrated the chunk-ordered kernel into `src/ocl/qemb.cl` for
`matmul_q8_t2` and `matmul_q8_t4` (scalar per-token accumulators, `uint4`
weight loads + `as_char16`, `float4` local activation loads, 4-weight chunks,
32-bit indices). t1 remains the earlier vector kernel. Verified on card vs CPU:
1 token -0.117137; 2 tokens 0.419835 (CPU 0.419834, within 1e-6); 3 tokens
0.045632 (CPU 0.045633); 16 tokens 0.041174 (CPU 0.041173); 17 tokens 0.066217
(CPU 0.066216). Warm non-verbose timings (second call in process): 1 token
196.5 ms; 2 tokens 191.1 ms; 3 tokens 290.7 / 290.4 / 290.7 ms (from 555 ms);
16 tokens 1195.3 ms (from 2240 ms; 2.8x faster than the 3337 ms baseline);
17 tokens 1387.0 ms. Verbose stage profile (3 tokens): matmul 253.1/253.7 ms,
attention 18.6, qk_norm_rope 5.5/5.7, rmsnorm 4.0, swiglu 2.2, embed_q8 0.3,
l2norm 0.2. (QEMB_VERBOSE adds per-stage drain overhead to the forward wall:
stage sum ~285 ms matches the 291 ms non-verbose warm time, while verbose
forward lines show extra sync gaps.)

Next: test low-register row blocking (2 rows/lane) with weight-scale folding
and separate LO/HI weight processing to halve shared activation reads.

Shared-load probe and staging/row-block ablation (all in `/tmp/qemb-exp/qbench.cl`):

- Local-load probe (4 independent accumulators, volatile loads):
  vec4-uniform 8.13 ns/warp-load (32 floats per iteration), scalar-uniform
  2.01 ns/warp-load (same 32 floats), scalar-stride4 4.05, scalar-conflict-free
  4.05, vec4-distinct 12.16. Uniform scalar loads are not faster per value than
  uniform float4; shared cost tracks the number of floats each lane requests.
- Isolation on big 61440x1024 (4 tokens):
  - `gemm_t4_chunk` baseline: 31.53 ms.
  - `gemm_t4_chunk_nolds` (constant p, no staging/barriers): 10.36 ms
    (6.85 GB/s, 24.4 GMAC/s) - close to the 8.0 ms stream.
  - `gemm_t4_chunk_ldsonly` (32 LDS.128 per block, no per-block staging or
    barriers): 23.08 ms.
  - `gemm_t4_chunk_stageonly` (staging global loads, local stores, two barriers,
    only 4 scalar LDS per block): 11.39 ms (wg=1024).
  So shared vector reads add ~12.7 ms above the no-shared baseline; per-block
  staging + two barriers add ~8.5 ms; together ~21 ms of 31.5 ms.
- All-warp staging (128 threads: each warp loads one token's 32 floats, one
  float per thread, instead of warp 0 doing four loads per thread):
  big 31.30 -> 25.89 ms; gu 4.17 -> 3.46; qkv 3.49 -> 2.98; down 2.84 -> 2.41;
  o 2.33 -> 1.81. Clear win on every shape. Applied to `matmul_q8_t2/t4` in
  `src/ocl/qemb.cl` (t2 uses local size 64 threads for its two tokens).
- Two-rows-per-lane with weight-scale folding (`gemm_t4_chunk_r2s`):
  old staging big 27.00 ms, gu 3.70, qkv 2.32, down 2.97, o 2.57; with all-warp
  staging big 23.68, gu 3.41, qkv 2.57, down 3.09, o 2.15. Only ~3-6% overall
  better on large matrices, worse on 1024-row matrices (too few warps).
  `r2s_nolds` (corrected to do all 4 tokens x 2 rows) is 17.41 ms vs R1 nolds
  10.36 ms, and WG size drops 672 -> 576 (likely one fewer resident group per
  SM, hurting global-load latency hiding); this cancels the halved shared reads.
  NOTE: that prototype has a bug - it uses row0's scale for both rows; fix to
  load separate sc for row1 before any use in the model.
- Transposed weight layout for row pairs (`gemm_t4_chunk_r2t_u`, 32-bit loads):
  raises WG back to 672 but the extra global load instructions make it slower
  (big 29.32 ms; down/o much worse). Not adopting.
- Local size 64 was slightly better for R2 on big (26.52 vs 27.00) but worse on
  gu/down/o; not a win.

All-warp staging integrated into `src/ocl/qemb.cl` (`matmul_q8_t2/t4`).
Verified on card vs CPU: fingerprints unchanged (-0.117137, 0.419835, 0.045632,
0.041174, 0.066217 all within 1e-6). Warm non-verbose timings: 3 tokens
236.8/237.1/237.2 ms (from 291 ms); 16 tokens 976.2 ms (from 1195 ms);
17 tokens 1172.9 ms; 1 token 196.9 ms; 2 tokens 175.3 ms. Verbose stage profile
(3 tokens): matmul 198.7/199.0 ms, attention 18.3/18.6, qk_norm_rope 5.6/5.8,
rmsnorm 3.8/3.9, swiglu 2.1, embed_q8 0.2/0.3, l2norm 0.1/0.2.

Next: prototype static double buffer (one barrier per block instead of two)
and chunked t1 (global float4 or local-staged), then test corrected 2-row
kernel on large-row matrices.

Follow-up on the all-warp kernel:

- Static double buffer (two local slots, one barrier per block,
  `gemm_t4_chunk_dbuf`): slower than two-barrier single buffer (big 27.92 vs
  25.93 ms; gu 3.80 vs 3.63; qkv 2.99 vs 2.89; down 2.17 vs 2.30; o 1.50 vs
  1.54). WG size fell 608 -> 544, likely the extra named locals/registers cost
  occupancy. Not adopting.
- Single-token chunk kernel (`gemm_t1_chunk`, global aligned float4 activation
  pointer, scalar per-block sum, same 4-weight chunk schedule): big
  13.64 ms (5.19 GB/s, 4.61 GMAC/s) vs old vector t1 big 20.8 ms; gu 2.36,
  qkv 2.13, down 1.59, o 1.03. Local-staged t1 was slower (big 14.82 ms).
  Integrated into `src/ocl/qemb.cl` as `matmul_q8_t1`, with the old add_res and
  token-offset behavior preserved.
  Verified on card vs CPU: 1 token -0.117136 (CPU -0.117137, 1e-6 difference
  from accumulation order), 2 tokens 0.419835, 3 tokens 0.045632, 16 tokens
  0.041174, 17 tokens 0.066217. Warm timings: 1 token 196.9 -> 164.3 ms;
  2 tokens 175.2 ms; 3 tokens 237.2 ms; 16 tokens 976.2 -> 973.0 ms;
  17 tokens 1172.9 -> 1140.5 ms.

Next: test all-warp variants with LO/HI weight scopes and weight-scale folding
to lower registers and raise occupancy (current all-warp R1 wg=608, 16 warps/SM;
nolds wg=672, 20 warps/SM). Then fix the 2-row prototype scales and test it on
large-row matrices.

LO/HI weight scopes (low-register all-warp variants, qbench):

- `gemm_t4_chunk_aw_split`: put the LO load + chunks 0-3 and the HI load +
  chunks 4-7 in separate scopes so only one `char16` is live at a time. Max
  work-group size rose 608 -> 896 threads. Big 25.99 -> 23.65 ms (2.99 GB/s,
  10.64 GMAC/s); gu 3.19 -> 3.03; qkv 2.59 -> 2.19; down 1.97 -> 2.02;
  o 1.54 -> 1.53. Win on large-row matrices, neutral on 1024-row matrices.
- `gemm_t4_chunk_aw_scale` (weight scaling instead of block temp sums): also
  wg=896, but slightly slower than split on gu/qkv/big (24.31 ms big).
- Corrected 2-row kernel (`gemm_t4_chunk_r2s_awfix`, separate scA/scB scales,
  all-warp staging, LO/HI scopes): qkv 2.10 vs 2.19 and big 23.86 vs 23.65,
  but down 2.59 vs 2.02 and o 1.99 vs 1.53 (too few warps for 1024-row
  matrices); wg still 544. Not adopting.

Applied the separate LO/HI scopes to `matmul_q8_t1/t2/t4` in
`src/ocl/qemb.cl`. Verified on card vs CPU: fingerprints unchanged within 1e-6
(-0.117136, 0.419835, 0.045632, 0.041174, 0.066217). Warm timings: 1 token
164.3 -> 149.1 ms; 2 tokens 175.2 -> 163.7 ms; 3 tokens 237.2 -> 222.8-224.9
ms; 16 tokens 973.0 -> 926.8 ms; 17 tokens 1140.5 -> 1069.2 ms.

Next: test local sizes with the lower-register kernel and an 8-token chunk
kernel (to halve weight sweeps on 16-token inputs).

8-token chunk prototype (`gemm_t8_chunk_aw`, local XL[64], each thread stages
two tokens, weight-scale folding, split LO/HI scopes):

| shape | t4 4 tokens | t8 8 tokens | t8 per-4 equivalent |
|---|---|---|---|
| gu 6144x1024 | 3.04 ms | 4.84 ms | 2.42 ms (-20%) |
| qkv 4096x1024 | 2.33 ms | 3.92 ms | 1.96 ms (-16%) |
| down 1024x3072 | 2.54 ms | 3.40 ms | 1.70 ms (-33%) |
| o 1024x2048 | 1.55 ms | 2.14 ms | 1.07 ms (-31%) |
| big 61440x1024 | 23.66 ms | 40.05 ms | 20.0 ms (+18% slower) |

T8 has wg=800. It is a clear win per token on the model's small matrices, and
slower on the huge stress shape; use T8 for real model token chunks >4.

Attention rewrite: the old kernel ran one 128-thread group per (token, head)
and gave one whole 128-element dot product to a single thread (up to 16 busy
threads out of 128). New kernel uses local size D/4=32 (one warp): each lane
holds a float4 of qi/kj, QK dot reduces through shared memory with a tree, and
the value accumulation is a float4 FMA per lane; softmax stays on lane 0.
Host launch changed to global n*H*(D/4), local D/4. Verified fingerprints:
1 token -0.117136, 2 tokens 0.419834, 3 tokens 0.045633, 16 tokens 0.041174,
17 tokens 0.066217 (all last-digit changes from reduction order, within 1e-6).
Warm timings: 1 token 149.1 -> 140.5 ms; 3 tokens 224.6 -> 208.4-209.2 ms;
16 tokens 926.8 -> 836.4 ms; 17 tokens 1069.2 -> 969.6 ms. Verbose profile at
16 tokens: matmul 749.8/750.2 ms, attention 40.1/39.9 (was 131.4/131.5),
qk_norm_rope 21.6/21.7, rmsnorm 4.7, swiglu 6.9, embed_q8 0.3, l2norm 0.1.

Next: integrate T8 into the backend dispatch for token chunks >4, verify
fingerprints and timings, then continue on matmul shared loads / 4-bit weights.

T8 integrated: added `matmul_q8_t8` (XL[64], two tokens staged per thread,
weight-scale folding, split LO/HI scopes) and backend dispatch: any remainder
> 4 tokens uses T8 (5-7 tokens ride it with slack), then 4/3 use T4, 2 uses T2,
1 uses T1. Activation buffers padded by 4 rows (`ensure_act(n+4)`).
Verified GPU vs CPU: 1 -0.117136, 2 0.419834, 3 0.045633, 4 -0.008407,
5 -0.077820 (CPU -0.077822, 2e-6), 7 0.027350 (CPU 0.027350), 9 0.059336,
16 0.041174 (CPU 0.041173), 17 0.066217 (CPU 0.066216). Warm timings:
3 tokens 209.4 ms; 5 tokens 335.5 ms; 16 tokens 836.4 -> 699.0 ms;
17 tokens 969.6 -> 834.7 ms. Verbose profile at 16 tokens: matmul
614.5/615.5 ms, attention 39.7, qk_norm_rope 21.1/21.3, rmsnorm 4.6/4.7,
swiglu 6.6, embed_q8 0.2/0.3, l2norm 0.1.

2-way split-K prototype (`gemm_t4_splitk2`: each workgroup has two 64-lane
halves, each half handles half the K blocks with its own local XLA/XLB, and
half 1 reduces its partial sums through a 2x64x4 local buffer; host launches
`g=rows*2`). qbench shape timings (4 tokens):

| shape | t4_chunk_aw_split | t4_splitk2 |
|---|---|---|
| gu 6144x1024 | 3.24 ms | 3.79 ms |
| qkv 4096x1024 | 2.82 ms | 3.10 ms |
| down 1024x3072 | 2.57 ms | 2.67 ms |
| o 1024x2048 | 1.81 ms | 1.92 ms |
| big 61440x1024 | 23.76 ms | 29.00 ms |

Split-K is rejected: wg drops from 896 to 672 (extra local buffers and
reduction code raise register pressure), and down/o still lose 4-6%. The grid
for 1024-row matrices was not the limiting factor.

16-token chunk prototype (`gemm_t16_chunk_aw`, local XL[128] float4 = 2 KiB,
four warps each stage four tokens, weight-scale folding, split LO/HI scopes):

| shape | t8 | t16 | 2x t8 vs t16 |
|---|---|---|---|
| gu 6144x1024 | 5.27 ms | 9.22 ms | 10.54 -> 9.22 ms (-13%) |
| qkv 4096x1024 | 3.94 ms | 6.51 ms | 7.88 -> 6.51 ms (-17%) |
| down 1024x3072 | 3.40 ms | 5.15 ms | 6.80 -> 5.15 ms (-24%) |
| o 1024x2048 | 2.16 ms | 3.28 ms | 4.32 -> 3.28 ms (-24%) |
| big 61440x1024 | 39.99 ms | 81.37 ms | 79.98 -> 81.37 ms (+2% slower) |

T16 wg=576; still wins per token on all real model shapes by halving weight
loads, conversions and barriers vs two T8 sweeps. Integrated `matmul_q8_t16`
with dispatch: remainder >= 13 uses T16 (13-15 ride it with slack; activation
buffer padding `n+4` covers the slack), 5-12 uses T8, then T4/T2/T1. Verified
GPU vs CPU: 13 tokens GPU 0.057994 vs CPU 0.057993; 16 tokens
0.041174 vs CPU 0.041173; 17 tokens 0.066217 vs CPU 0.066216. Warm timings:
3 tokens 209.9 ms; 13 tokens 634.5 ms; 16 tokens 699.0 -> 651.9 ms; 17 tokens
834.7 -> 791.4 ms. Verbose profile at 16 tokens: matmul 572.6/573.5 ms
(was 614.5/615.5), attention 39.6/39.9, qk_norm_rope 21.1/21.5, rmsnorm
4.8/4.9, swiglu 6.4/6.7.

T16 multi-block staging prototypes (`gemm_t16_p2/p4`, 2 or 4 K blocks staged
per barrier). First run had a staging stride bug (used 128 float4 instead of
512 floats per block, so blocks overlapped); after fixing, qbench timings:

| shape | t16 | t16_p2 | t16_p4 |
|---|---|---|---|
| gu 6144x1024 | 9.15 ms | 8.78 ms | 8.83 ms |
| qkv 4096x1024 | 6.20 ms | 6.37 ms | 6.32 ms |
| down 1024x3072 | 4.77 ms | 5.05 ms | 5.02 ms |
| o 1024x2048 | 3.26 ms | 3.24 ms | 3.72 ms |
| big 61440x1024 | 81.51 ms | 80.22 ms | 78.94 ms |

Gains are small or negative on the model shapes (qkv/down/o lose), so not
adopted. Also tested T8_p4 (wg 800->736): gu5.15->5.18, qkv3.93->3.89,
down3.42->3.37, o2.48->2.49, big40.12->39.33; roughly neutral, not adopted.

T4 four-block staging (`gemm_t4_p4`: XL[128] float4 = 2 KiB, four K blocks
staged per barrier, local size128, 8 iterations for K=1024; wg 896->800):
qbench gu 3.44->3.50, qkv 2.49->2.39, down 2.27->1.95, o 1.59->1.53,
big 23.71->23.67 (small-shape run-to-run variance is a few per cent; p4 won
qkv/down/o in both runs). Integrated into `matmul_q8_t4`; all model nblk
values (32, 64, 96) are multiples of four. Verified GPU vs CPU: 3 tokens
0.045633, 12 tokens 0.057994 vs CPU 0.057993, 16 tokens 0.041174. Warm
timings: 3 tokens 209.9 -> 201.9 ms; 5 tokens 336.0 ms; 12 tokens 635.1 ms;
16 tokens 652.9 ms; 17 tokens 790.7 ms. Verbose 3 tokens: matmul 188 ->
179.4/179.5 ms, attention 3.0, qk_norm_rope 5.7/5.8, rmsnorm 3.8/3.9,
swiglu 2.1.

Local-size sweep (generic staging kernel, 128 vs 256/512 threads; larger
workgroups share one staged activation buffer across more output rows, so
staging loads and barrier waits per row fall):

| shape | t4 L128 | t4 L256 | t8 L128 | t8 L256 | t16 L128 | t16 L256 | t16 L512 |
|---|---|---|---|---|---|---|---|
| gu | 3.64 | 3.64 | 5.33 | 5.17 | 8.79 | 8.14 | 8.78 |
| qkv | 2.83 | 2.86 | 3.98 | 3.90 | 6.66 | 6.30 | 6.23 |
| down | 2.53 | 2.61 | 3.50 | 3.34 | 5.25 | 4.94 | 4.87 |
| o | 1.84 | 1.85 | 2.40 | 2.35 | 3.37 | 3.13 | 3.16 |
| big | 24.65 | 25.45 | 40.69 | 40.52 | 83.25 | 77.84 | 77.32 |

T4 keeps local size128 (L256 slightly worse). T8 and T16 use local size256
(8 warps; T8 each warp stages one token, T16 each warp stages two tokens);
T16 L512 was mixed (worse on gu, slightly better on qkv/down/big). Host now
launches T8/T16 at local256 with global rounded up to a multiple of the local
size. Verified fingerprints: 5 -0.077820, 13 0.057994, 16 0.041174,
17 0.066217 (all unchanged). Warm timings: 5 tokens 335.5 -> 327.3 ms;
13 tokens 634.5 -> 600.8 ms; 16 tokens 651.9 -> 620.4 ms; 17 tokens
791.4 -> 755.3 ms. Verbose 16 tokens: matmul 572.6 -> 538.9 ms, attention
39.7, qk_norm_rope 21.0/21.3, rmsnorm 4.8/4.9, swiglu 6.5/6.7.

Attention reduction rewrite: instead of a 5-barrier tree reduction per key,
compute partial dots for up to 16 keys, store them in local red[lane*17+key]
(bank-conflict-free stride 17), then one lane per key sums across 32 lanes.
Two barriers per 16-key chunk instead of five per key. Host local red arg
raised from D floats to (D/4)*17 floats. At 16 tokens attention fell 39.7 ->
32.1 ms; 3-token attention rose 3.0 -> 3.6 ms (warm 3 tokens 201.9 -> 202.3,
neutral); 16 tokens 620.4 -> 612.4 ms; 17 tokens 755.3 -> 746.0 ms.
Fingerprints unchanged (1 -0.117136, 3 0.045633, 16 0.041174, 17 0.066217).

QK-norm/RoPE first rewritten at local size D/4=32 with float4 lanes: slower
(16-token qk_norm_rope 21.1 -> 28.7 ms) because one-warp workgroups hit the
resident-block limit. Rejected that launch. Then packed heads: each 32-lane
warp handles one head with float4 lanes, and `kQkHeads` warps share a
workgroup (same barriers). Attention similarly packs `kAttnHeads` heads of the
same token per workgroup (same barrier sequence; local scores/red per warp).
Tested 4 vs 8 heads:

| stage (16 tokens) | before packing | 4 heads | 8 heads |
|---|---|---|---|
| attention | 32.1 ms | 18.3-18.6 ms | 20.8 ms |
| qk_norm_rope | 21.1 ms | 15.5-15.7 ms | 16.2 ms |

Kept `kQkHeads=4`, `kAttnHeads=4` (local size 128). New fingerprints: 5
-0.077822 (matches CPU -0.077822), 12/13 0.057992 (CPU 0.057993, 1e-6),
16 0.041175 (CPU 0.041173, 2e-6), 1 -0.117136, 3 0.045633, 17 0.066217.
Warm timings: 1 token 142.5 ms; 3 tokens 200.9 ms; 5 tokens 321.1 ms;
13 tokens 584.0 ms; 16 tokens 591.3 ms; 17 tokens 727.1 ms. Verbose 16
tokens: matmul 538.8 ms, attention 18.3 ms, qk_norm_rope 15.5/15.6 ms,
rmsnorm 4.7 ms, swiglu 6.5 ms.

QK-norm packed workgroups then share one RoPE cos/sin table: warp 0 computes
cos/sin for all D/2 pairs into local csn[128] while the other warps normalize,
then the existing barrier orders both before rotation. Replaces 4x redundant
pow/cos/sin per token/head group. 16-token qk_norm_rope 15.5 -> 13.1-13.3 ms;
warm 3 tokens 199.0 ms, 16 tokens 590.1 ms, 17 tokens 724.7 ms. Fingerprints
unchanged: 1 -0.117136, 3 0.045633, 5 -0.077822, 16 0.041175, 17 0.066217.
Attention 18.6 ms, matmul 538.7 ms.

Two-row-per-lane T8 prototype (`gemm_t8_r2`, 8 tokens x 2 rows/thread, grid
rows/2, local XL[64]): qbench L256 gu 5.07 ms, qkv 3.71, down 4.40, o 3.37,
big 40.31 (vs T8 R1 L256 5.17/3.90/3.34/2.35/40.52). It roughly matches T8
per sweep (wg drops 800 -> 512 and the second weight stream cancels the halved
shared loads) and two sweeps are slower than T16 L256 (16.28 vs 17.62 ms on
gu; down/o much worse from only 2 workgroups). Rejected.

RMSNorm and SwiGLU vectorized to float4 (RMSNorm: each thread sums/writes
float4 chunks, host unchanged local128; SwiGLU: float4 gate/up pairs, host
grid n*ff/4). Verified fingerprints: 1 -0.117136, 3 0.045633, 5 -0.077821
(CPU -0.077822, 1e-6), 12 0.057992 (CPU 0.057993), 16 0.041175 (CPU
0.041173, 2e-6), 17 0.066217 (CPU 0.066216). 16-token verbose: swiglu
6.5 -> 3.8 ms, rmsnorm 4.7 -> 4.1 ms, matmul 538.3, attention 18.4,
qk_norm_rope 13.3. Warm timings: 1 token 140.3 ms; 3 tokens 198.6 ms;
5 tokens 318.9 ms; 13 tokens 579.9 ms; 16 tokens 587.0 ms; 17 tokens
717.7 ms.

1024-token work: baseline before tiled attention was 269.4 s total (attention
222.5 s, matmul 34.4 s, qk 0.66 s, rmsnorm 0.074 s, swiglu 0.166 s;
fingerprint 0.165391). Added `attention_tiled` for n>=32: local size 512
(16 warps), each warp owns one query token in a 16-token tile, BK8 keys per
iteration, online softmax, float4 output accumulators, parallel QK reduction
and parallel exp. First version (one head per warp, grid tiles*H) gave 1024
verbose total 80.27 s, attention 33.78 s, matmul 34.43 s, fingerprint
0.165390. Then GQA2 sharing: each warp handles both query heads of one KV
head, grid tiles*HK, BK8, local memory 48.25 KB (fits 48 KB limit), wg=544.
At n=256 one-layer attnbench: 80.9 ms base -> 58.25 ms opt1 (parallel
reduction/exp, had stale-m bug) -> 56.01 ms GQA BK4 -> 42.80 ms GQA BK8.
GQA8 ablations at n=256: noexp 40.52, nokvload 37.79, nokvshared 30.45,
nobar 37.31 ms. Integrated GQA8 as `attention_tiled` with host condition
n>=32 && H==2*HK and grid tiles*HK*512. Verified n=32 GPU 0.149735 vs CPU
0.149734; n=1024 fingerprint 0.165392; n=1024 verbose total 64.06 s
(attention 17.66 s, matmul 34.43 s, qk 0.663 s, rmsnorm 0.074 s, swiglu
0.166 s); non-verbose 1024 total 54.73 s (18.7 tok/s). Warm 32 tokens
1161.4 ms. 16-token fingerprint unchanged 0.041175.

T16 staging rewrite: XL[1024] float4 (16 KiB) holds eight 32-value K blocks
for all sixteen tokens; local size 512 (16 warps), each warp stages one token
with two float4 loads/stores, one barrier pair per eight K blocks. qbench
prototype at L512: p8v gu 8.19, qkv 5.87, down 4.61, o 3.37, big 71.87 ms vs
base L256 8.66/6.18/4.89/3.69/77.87. Integrated into `matmul_q8_t16` with
host local size 512. First attempt had a macro bug (CHUNK16 lacked the block
offset), which made the compiler hoist all 512 activation floats into private
memory (priv=2256 bytes) and produce wrong output; fixed by passing OFF.
Verified fingerprints 16 0.041175, 17 0.066217, 32 0.149735, 1024 0.165392.
Warm timings: 16 tokens 587.0 -> 550.1 ms; 17 tokens 717.7 -> 680.5 ms;
32 tokens 1161.4 -> 1089.7 ms; 1024 non-verbose 54.73 -> 52.42 s; 1024
verbose matmul 34.43 -> 32.19 s. Program build rose to ~0.48 s from the
unrolled eight-block code.

Attention barrier/layout rewrite: running max moved to shared memory so the
exp lanes compute it without the extra barrier (n=256 attnbench 42.8 ->
38.36 ms), and K/V stored as four scalar planes for conflict-free shared
loads (38.36 -> 37.25 ms). Integrated into `attention_tiled`. Fixed a bug
where only lane 0 wrote the new max (head B needed lane 16). Verified n=32
GPU 0.149735 vs CPU 0.149734; n=1024 fingerprint 0.165392. 1024 verbose:
attention 17.66 -> 15.06 s, matmul 32.22 s, qk 0.663 s, rmsnorm 0.074 s,
swiglu 0.166 s; non-verbose total 49.91 s (20.5 tok/s).

Attention reduction layout: key-major padded QK partials (stride 36, one lane
per head/key, eight float4 shared loads) cut attnbench n=256 37.25 ->
35.34 ms. Integrated into `attention_tiled`. Also tested T16 loop-compute
variant (wg 576, not enough for 3 groups at L256) which was slightly slower;
rejected. Verified n=32 GPU 0.149735 vs CPU 0.149734; n=1024 fingerprint
0.165390 (within 2e-6 of 0.165392). 1024 verbose: attention 15.06 -> 14.37 s,
matmul 32.20 s, qk 0.663 s, rmsnorm 0.074 s, swiglu 0.166 s; non-verbose
total 49.16 s (20.8 tok/s).

## Sources

- NVIDIA Fermi whitepaper: https://www.nvidia.com/content/PDF/fermi_white_papers/NVIDIA_Fermi_Compute_Architecture_Whitepaper.pdf
- CUDA 5.0 programming guide, Table 2 CC 2.1 throughputs: https://academicweb.nd.edu/~zxu2/acms60212-40212/CUDA_C_Programming_Guide.pdf
- Lai & Seznec, SGEMM on Fermi/Kepler: https://inria.hal.science/hal-00789958/document
- nouveau power management / pstate: https://nouveau.freedesktop.org/PowerManagement.html
- Phoronix Fermi clocks on nouveau: https://www.phoronix.com/review/nouveau_fermi_clocks
- nouveau-fix GF108 reclocking: https://github.com/xnderv/nouveau-fix
- Mesa rusticl docs: https://docs.mesa3d.org/rusticl
- Mesa envvars (RUSTICL_DEBUG, NIR_DEBUG, NV50_PROG_DEBUG): https://docs.mesa3d.org/envvars.html
- Mesa rusticl feature matrix: https://docs.mesa3d.org/features.txt
- nvc0 compute launch path: https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/nvc0/nvc0_compute.c
- rusticl/Nouveau compiler state report: https://github.com/darktable-org/darktable/issues/16564
- Phoronix rusticl kernel latency: https://www.phoronix.com/review/nvidia-nvk-linux-618-mesa-26/9
- Inter-workgroup barrier (OOPSLA 2016): https://www.doc.ic.ac.uk/~afd/papers/2016/OOPSLA.pdf
- llama.cpp Adreno GEMV kernel: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-opencl/kernels/gemv_noshuffle_q4_k_f32_tiled.cl
- inferzero OpenCL GEMV tuning notes: https://raw.githubusercontent.com/rizagp/inferzero/main/docs/lessons-intel-arc-igpu.md
- OKLM OpenCL fusion notes: https://www.nilorea.net/Utils/OKLM/docs/docs/opencl.html
- llama.cpp quantization docs: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- Qwen3-Embedding-0.6B GGUF fidelity table: https://huggingface.co/smarttasks/Qwen3-Embedding-0.6B-GGUF
- Embedding quantization fidelity study: https://huggingface.co/blog/TiGa-RCE/embedding-quantization-retrieval-vs-representation
- PTX dp4a requires sm_61: https://ptx.poole.ai/docs/09-instruction-set/01-integer-arithmetic/dp4a
- Agner Fog instruction tables (Ivy Bridge): https://www.agner.org/optimize/instruction_tables.pdf
- uops.info pmaddubsw: https://uops.info/html-instr/VPMADDUBSW_XMM_XMM_XMM.html
- Legacy llama.cpp AVX1 benchmarks: https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html
- i7-3632QM specs: https://www.intel.com/content/www/us/en/products/sku/71458/intel-core-i73632qm-processor-6m-cache-up-to-3-20-ghz-rpga/specifications.html
