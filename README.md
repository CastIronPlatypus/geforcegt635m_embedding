# qwen3emb

Run **Qwen3-Embedding-0.6B** on a 2012 Fermi laptop GPU (GeForce GT 635M, compute
capability 2.1) with a runtime written from scratch.

Why from scratch: CUDA 9 dropped `sm_2x`, PyTorch needs `sm_50` or newer, and
NVIDIA never shipped a Vulkan driver for Fermi. The only compute API left on this
card is **OpenCL 1.1**, through Mesa `rusticl` on top of `nouveau`. No framework
targets that, so this repo implements the model directly.

## Target hardware

| Part | Value |
|---|---|
| GPU | GF108M GeForce GT 635M, 96 cores, 2 GB DDR3, ~28.8 GB/s, OpenCL 1.1 |
| CPU | i7-3632QM, 4C/8T, AVX + F16C, no AVX2/FMA |
| Host | `darksloth`, Ubuntu 24.04, kernel 7.0 |

## Status

1. **Reference path (`qemb`, CPU)** — plain fp32 forward pass. Implemented and
   verified against the same Q8_0 weights loaded into HuggingFace `transformers`:
   embeddings match to 1e-6.
2. **GPU path (`qemb-ocl`)** — the same graph as OpenCL 1.1 kernels. Everything
   (token embedding, RMSNorm, RoPE, attention, SwiGLU, last-token pooling, L2
   norm) runs as a kernel, so per call the host only uploads the token ids and
   reads back 1024 floats. `QEMB_VERBOSE=1` prints stage timings and the
   transfer count.

   The GEMM is the whole performance story, and it is shaped by two measurements
   on this part. First, a warp that reads 512 contiguous bytes per instruction
   streams at ~16 GB/s, while the same bytes read at a stride of one row (or as
   a 4-byte-per-lane gather) fall to 0.3–0.9 GB/s: coalescing decides everything.
   Second, a lane can own a whole output row without any cross-lane reduction,
   as long as the weights are stored so that the 32 rows of a tile are adjacent
   for each weight block.

   So Q8_0 matrices are repacked once at load into a tiled layout — for a row of
   tile `t`, block `b`, lane `l`: the low and high 16 bytes of the block at
   `((t*nblk+b)*32+l)*16` in separate `lo`/`hi` buffers, and the fp32 dequant
   scale at `(t*nblk+b)*32+l`. Each lane loads its 32 weight bytes with one
   `uint4` pair (`as_char16`), accumulates its own row in registers, and the
   result is final: there is no partial-sum buffer and no second reduction pass.
   Token batches keep one scalar accumulator per token, so one sweep of the
   weights serves up to sixteen tokens (`matmul_q8_t1/t2/t4/t8/t16`; 3 tokens
   ride the four-slot kernel with a slack token, 5-7 tokens ride the eight-slot
   kernel, and 13-15 tokens ride the sixteen-slot kernel with slack tokens,
   because this driver's shader translator rejects three-accumulator shapes).
   The multi-token kernels walk one 4-weight chunk at a time and stage each
   32-value activation block in a fixed local buffer. T4 stages four K blocks
   per barrier at local size 128; T8 uses 256-thread workgroups; T16 uses a
   512-thread workgroup and stages eight K blocks (16 KiB of local memory) per
   barrier, with each warp staging one token using two float4 loads/stores.
   Low and high weight halves are loaded in separate scopes to keep register
   pressure low. For short inputs, attention and QK-norm/RoPE pack four heads
   of one token into each 128-thread workgroup (one 32-lane warp per head);
   each lane handles a float4 of the 128-element head dimension, attention
   reduces up to 16 keys per lane-bank in two barriers instead of a tree per
   key, and QK-norm computes each workgroup's RoPE cos/sin table once in
   shared memory. For inputs of 32 tokens or more, a tiled causal attention
   kernel uses 16 warps per workgroup, one query token per warp, and each warp
   handles both query heads of one GQA pair so a shared 8-key K/V tile serves
   32 query-heads; online softmax keeps two float4 accumulators per lane.

   Q, K and V weights are packed into one 4096-row matrix and run as one
   matmul; gate and up are packed into one 6144-row matrix and SwiGLU writes
   its result in place to the gate half; the residual add is folded into the O
   and down projection epilogues; QK RMSNorm and RoPE run in one kernel;
   activation buffers are cached across calls. Each layer now runs 9 kernels
   instead of 15. Measured gain from this pass is small (~1-2%): the matmuls
   are ~95% of GPU time, and all launch gaps together are only a few ms.

   The CPU path was verified against HuggingFace `transformers` Q8_0 to 1e-6.
   The fused GPU path was verified on the GT 635M (rusticl device `NVC1`)
   against the CPU path at 2, 3, 5, 7, 9, 10, 12, 13, 16 and 17 tokens (every
   matmul path: t1, t2, t4, t8 and t16). Fingerprints agree to 2e-6 with
   last-digit rounding differences only.
3. **Measure** — warm non-verbose runs on `darksloth` with
   `RUSTICL_ENABLE=nouveau`:

   | input | GPU forward (warm) | CPU reference |
   |---|---|---|
   | "hello world" (3 tokens) | 0.20 s | 1.30 s |
   | 16-token input | 0.59 s | 6.84 s |
   | 1024-token input | 49.9 s | - |

   Warm timings: 3 tokens 198.6 ms; 16 tokens 550.1 ms; 17 tokens
   680.5 ms; 13 tokens 579.9 ms; 1 token 140.3 ms; 5 tokens 318.9 ms;
   32 tokens 1089.7 ms; 1024 tokens 49.91 s (20.5 tok/s, down from 269.4 s
   before tiled attention). The first call in a process also pays the one-time
   load: program build ~0.48 s plus weight repack/upload ~1.0 s. Two repeated
   runs differ by under 0.5%.

   Breaking that down: 440M layer weights are swept per token chunk, which is
   495 MB in the tiled layout. On the 3-token call, matmul kernels take ~179 ms
   and all other kernels ~19 ms of the ~199 ms warm time; launch gaps are hidden
   by async queueing (about 5 ms when forced to drain). At 1024 tokens, verbose
   stage times are matmul 32.22 s, attention 15.06 s, qk_norm_rope 0.66 s,
   swiglu 0.17 s, rmsnorm 0.07 s (verbose adds ~10 s of drain overhead; the
   non-verbose total is 49.9 s). Measured ceilings:
   ~9 GB/s for a pure stream (the older ~16 GB/s probe was not reproducible),
   ~78 GMAC/s for arithmetic, and shared activation reads plus staging still
   cost most of the matmul time. `GPU_PLAN.md` records the research, the
   stage profile, and the staged plan for reaching 10x on the GPU alone.

## Model facts

28 blocks, hidden 1024, 16 q heads / 8 kv heads, head_dim 128 (so Q/K/V are 2048
and 1024 wide while the residual stream is 1024), FFN 3072, vocab 151,669, RoPE
theta 1e6, RMSNorm eps 1e-6, SwiGLU, per-head QK-norm. Pooling: last token, then
L2 normalize. The tokenizer appends `<|endoftext|>` (id 151643), matching the HF
post-processor, and adds no BOS.

`qemb-ocl` requires a Q8_0 GGUF; `qemb` accepts any quantization the loader can
dequantize.

## Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/qemb ~/qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf "hello world"

# rusticl only advertises the Fermi card when its driver is enabled explicitly.
RUSTICL_ENABLE=nouveau ./build/qemb-ocl ~/qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf "hello world"
```

Dependencies for the GPU path on Ubuntu 24.04: `mesa-opencl-icd`, `libclc-20`,
`ocl-icd-opencl-dev`, `opencl-headers` (plus `usermod -aG render jared` for
access to `/dev/dri/renderD*`).

## Device access note

### Finding and logging in to the laptop

- On the local network the laptop is **`10.0.0.189`**, user **`jared`**. The
  router DNS at `10.0.0.1` resolves `darksloth` to this address:
  `dig @10.0.0.1 darksloth +short`. Reverse lookup of `10.0.0.181` returns
  `darksloth-7` and the same SSH host key, so both addresses are the same
  host. The Mac running this repo is `10.0.0.171`.
- The Tailscale name `darksloth` (IP `100.68.46.55`) works only while Tailscale
  is up on the laptop. When Tailscale is down, use the LAN address above.
- SSH uses the Mac key `~/.ssh/id_ed25519`. If the laptop rejects the key,
  install it once with the laptop password:
  ```sh
  cat ~/.ssh/id_ed25519.pub | ssh jared@10.0.0.189 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'
  ```
- Remote copy of this repo: `~/qemb-src` on the laptop. Model file:
  `~/qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf`. Sync and build from the Mac with:
  ```sh
  rsync -az src CMakeLists.txt jared@10.0.0.189:~/qemb-src/
  ssh jared@10.0.0.189 'cd ~/qemb-src && cmake --build build -j'
  ```
- Clock state (performance state, `pstate`) is in
  `/sys/kernel/debug/dri/0/pstate`; reading it may need root. Rusticl requires
  `RUSTICL_ENABLE=nouveau` on every remote run.

`rusticl` needs `/dev/dri/renderD*`, which belongs to the `render` group. `jared`
is in that group on `darksloth`, so the plain system packages work and no
container is needed.

`rusticl` hard-codes `/usr/lib/clc` for its SPIR-V builtins, so `mesa-opencl-icd`
and `libclc-20` must be installed and visible at that path. It also does not
advertise nouveau devices by default: without `RUSTICL_ENABLE=nouveau` the
platform reports zero devices.
