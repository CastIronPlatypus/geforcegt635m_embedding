# GPU speed plan: 10x on the GeForce GT 635M

This document records the measured state, the research findings, the proposed
changes, and the order to try them. The target is a 10x faster GPU forward pass
on the Fermi card, with no CPU compute engine.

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

## Baseline

Warm runs on `darksloth` with `RUSTICL_ENABLE=nouveau`, before this pass:

| input | GPU forward | GPU per call | CPU reference |
|---|---|---|---|
| "hello world" (3 tokens) | 0.87 s | 1.82 s | 1.34 s |
| 16-token sentence | 2.13 s | 3.08 s | 6.01 s |

"Per call" includes the one-time weight repack (0.94 s at load). The model has
440.4M layer weights. At Q8_0 (1.0625 B/weight) that is 468 MB. The repacked
layout (`LO` 16 B + `HI` 16 B + fp32 scale 4 B per 32 weights) is 1.125 B/weight,
so one full sweep is **495 MB**, not the 364 MiB written earlier in the README.

## What the timings say

The current code launches one kernel per operation. For 3 tokens:

- 15 launches per layer x 28 layers + embed + final norm + L2 = **423 launches**.
- For 16 tokens, each of the 7 matrix multiplies runs 4 four-token chunks, so
  each layer has 36 launches: **1011 launches**.

Fitting the two measured points to "fixed cost per call + cost per 4-token
chunk" gives:

- **0.45 s fixed per call**, independent of token count.
- **0.42 s per 4-token chunk**, independent of token count within the chunk.

The fixed part has 227 non-matmul launches (RMSNorm, RoPE, attention, add,
SwiGLU, embed, norm, L2). Their GPU work is tiny, so ~2 ms per dispatch is
driver/host gap: the GPU sits idle for about half of a 3-token call. The
0.42 s chunk contains 196 matmul launches (~2.1 ms each), which is either
streaming/dotting at ~1.2 GB/s effective or launch-gap dominated, or a mix of
both. One measurement on the card separates those two cases.

So there are two walls:

1. **Dispatch overhead**: ~423 tiny-to-medium kernels per call, each costing
   about 2 ms of wall-clock gap on rusticl/nouveau.
2. **GEMM throughput**: effective weight rate around 1.2 GB/s versus a measured
   pure-stream ceiling of ~16 GB/s and a register-compute ceiling of
   ~31 GMAC/s.

A 10x target is 87 ms for 3 tokens and 213 ms for 16 tokens. The 16-token case
is 7.04 GMAC of arithmetic; at 31 GMAC/s that is 227 ms of FMA alone, so 10x
there needs higher effective FMA rate (closer to the full-clock peak) or fewer
wasted operations, not just launch cuts.

## Research findings

### Fermi GF108 hardware

- GF108: 2 SMs x 48 FP32 cores = 96 cores, 32K 32-bit registers per SM,
  63 registers/thread max, 48 resident warps (1536 threads) per SM, 48 KB
  shared per block, 32 banks x 4 bytes. CC 2.1 adds 8 SFUs per SM.
### Per-SM throughput and kernel design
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

Check `/sys/kernel/debug/dri/0/pstate` on `darksloth`; if in a low state, switch
to the high state (root) or test `nouveau-fix`. Re-measure. This can be a free
2-3x and changes every later number.

### P1: measure before deeper kernel work

1. Run one matmul kernel alone with device events; run many identical kernels
   back-to-back. This separates launch gap from device time.
2. Microbenchmark ladder with the current weight layout: weights-only load ->
   load + convert -> load + convert + FMA (1 token and 4 tokens), with and
   without local x staging, with and without barriers, with 1/2/4 rows per lane.
3. Dump NIR (`RUSTICL_DEBUG=nir` with cache disabled) and check that `vload16`
   becomes `LDG.128` and that there are no local-memory spills. Expect low
   register counts because the compiler has no occupancy cap.

### P2: cut launches and fixed per-call cost

Implemented in this pass (build-tested; needs GPU re-verification when the host
is reachable):

- Cache activation buffers in the engine instead of creating 13 `cl_mem`
  buffers per embed call; reuse a token buffer via `clEnqueueWriteBuffer`.
- Concatenate Q, K, V weights into one 4096-row matrix and one matmul launch.
  Output is a single per-token 4096-wide slice `[q | k | v]`.
- Fuse head RMSNorm + RoPE for Q and K into one kernel (`qk_norm_rope`), using
  the combined QKV slice layout.
- Concatenate gate and up weights into one 6144-row matrix and one matmul
  launch; SwiGLU runs in place on the combined buffer, writing the gate half.
- Fold the residual add into the O-projection and down-projection matmuls
  (`add_res` flag): those projections write directly into the residual buffer.
- Double-buffer the local activation block in the multi-token kernels so the
  second barrier per block is removed (1 barrier per block instead of 2).

Launch count after this pass: 9 per layer for one chunk (RMSNorm attn, QKV,
QK-norm+RoPE, attention, O+residual, RMSNorm ffn, gate+up, SwiGLU,
down+residual) = 255 launches per 3-token call versus 423 before. For 16 tokens
the four matmuls run 4 chunks each, so 21 per layer = 591 launches versus 1011
before.

Still to do:

- Persistent megakernel with a hand-rolled grid barrier for the whole forward
  pass on the 2 SMs (target: 1 launch per call). This is the big remaining
  launch-overhead win, but it is fragile if register/local usage changes
  residency; implement after the per-layer fusions are verified.
- Consider fusing attention + O projection or norm+projection only if measured
  to win; do not fuse RMSNorm into matmul blindly.

### P3: rewrite the GEMM inner loop for Fermi issue rates

- Row blocking: 2-4 output rows per lane so each block of activations loads
  once and feeds multiple rows. Keep registers under ~40/thread to preserve
  occupancy (32K regs/SM).
- No per-block barriers or local staging in the K loop. If activations are
  staged, stage only a small chunk or read from global/L1 with row blocking.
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

- 2026-12-16: wrote this plan. Implemented P2 launch fusions and buffer reuse
  in `src/ocl/backend_ocl.cpp` and `src/ocl/qemb.cl`: cached activation/token
  buffers, combined QKV matrix, combined gate+up matrix with in-place SwiGLU,
  fused QK-norm+RoPE, residual-add epilogue flag on the GEMMs, x row stride for
  the combined buffers, and double-buffered local activation slots in the
  multi-token kernels (one barrier per block). Local compile check passes.
  `ubs` on the changed C++ file reports only the two known `= delete` false
  positives (exit 1); `ubs` does not scan `.cl` files. SSH key access to
  `jared@10.0.0.189` is set up; GPU run and accuracy check are still pending.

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
