// OpenCL backend for Qwen3-Embedding on the GeForce GT 635M (Fermi).
//
// Weights arrive as GGUF Q8_0 (34-byte blocks) and are repacked once, on load,
// into a plain int8 payload buffer plus a separate fp32 scale buffer. That
// layout lets the GEMM read weights with vector loads and keeps the dequant
// scale out of the inner loop.
//
// The fp32 graph in src/cpu.cpp is the specification. Every stage of the
// forward pass runs as a kernel; per embed() call the host only uploads the
// token ids and reads back the final 1024 floats.
//
// Set QEMB_VERBOSE=1 to print stage timings and the host transfer count.

#if defined(__APPLE__)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model.h"

namespace qwen3 {
namespace {

// Rows per GEMM work-group. Each lane owns a whole output row, so the group size
// only sets scheduling granularity; 128 measured fastest on this device.
constexpr int kMmLocal = 128;
constexpr int kEmbedLocal = 128;
// Tokens accumulated per sweep of the weights. The kernels are specialised for
// 1..4 tokens; a wider batch runs several sweeps.
constexpr int kTokChunk = 4;

void check(cl_int e, const char *what) {
    if (e != CL_SUCCESS) {
        throw std::runtime_error(std::string(what) + " (OpenCL error " + std::to_string(e) + ")");
    }
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    static const clock::time_point t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

bool verbose() {
    static const bool v = std::getenv("QEMB_VERBOSE") != nullptr;
    return v;
}

std::string read_text(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open kernel source: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// IEEE fp16 -> fp32, exact (subnormals, inf and NaN included).
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t m = man;
            int shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            bits = sign | ((uint32_t)(113 - shift) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct Buffer {
    cl_mem m = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&o) noexcept : m(o.m) { o.m = nullptr; }
    Buffer &operator=(Buffer &&o) noexcept {
        if (this != &o) {
            if (m) clReleaseMemObject(m);
            m = o.m;
            o.m = nullptr;
        }
        return *this;
    }
    ~Buffer() {
        if (m) clReleaseMemObject(m);
    }
};

// One Q8_0 matrix in the tiled layout the kernels expect: the low and high 16
// bytes of every 32-weight block live in separate buffers so each warp load
// covers 512 contiguous bytes (see the header of qemb.cl).
struct QMat {
    int rows = 0;
    int cols = 0;
    int nblk = 0;
    int ntile = 0;
    cl_mem lo = nullptr;  // low 16 bytes of each block
    cl_mem hi = nullptr;  // high 16 bytes of each block
    cl_mem st = nullptr;  // fp32 scale per block, tiled alongside
};

struct Layer {
    QMat q, k, v, o, gate, up, down;
    cl_mem attn_norm = nullptr;
    cl_mem q_norm = nullptr;
    cl_mem k_norm = nullptr;
    cl_mem ffn_norm = nullptr;
};

struct Engine {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;

    cl_kernel k_embed = nullptr;
    cl_kernel k_rms = nullptr;
    cl_kernel k_t1 = nullptr;
    cl_kernel k_t2 = nullptr;
    cl_kernel k_t4 = nullptr;
    cl_kernel k_hnr = nullptr;
    cl_kernel k_attn = nullptr;
    cl_kernel k_swiglu = nullptr;
    cl_kernel k_add = nullptr;
    cl_kernel k_l2 = nullptr;

    QMat tok;
    cl_mem out_norm = nullptr;
    std::vector<Layer> layers;
    Config cfg;
    long transfers = 0;  // host <-> device copies during forward passes
    std::map<std::string, double> prof;  // per-kernel device ms, verbose only

    ~Engine() {
        cl_kernel ks[] = {k_embed, k_rms, k_t1, k_t2, k_t4,
                          k_hnr, k_attn, k_swiglu, k_add, k_l2};
        for (cl_kernel k : ks) {
            if (k) clReleaseKernel(k);
        }
        if (program) clReleaseProgram(program);

        auto rel = [](cl_mem &m) {
            if (m) {
                clReleaseMemObject(m);
                m = nullptr;
            }
        };
        auto rel_mat = [&](QMat &m) {
            rel(m.lo);
            rel(m.hi);
            rel(m.st);
        };
        rel_mat(tok);
        rel(out_norm);
        for (Layer &L : layers) {
            rel_mat(L.q);
            rel_mat(L.k);
            rel_mat(L.v);
            rel_mat(L.o);
            rel_mat(L.gate);
            rel_mat(L.up);
            rel_mat(L.down);
            rel(L.attn_norm);
            rel(L.q_norm);
            rel(L.k_norm);
            rel(L.ffn_norm);
        }
        if (queue) clReleaseCommandQueue(queue);
        if (ctx) clReleaseContext(ctx);
    }

    explicit Engine(const std::string &model_path, const Config &c) : cfg(c) {
        pick_device();
        cl_int err = CL_SUCCESS;
        ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        check(err, "clCreateContext");
        // Profiling costs a measurable amount per dispatch on this stack, so it
        // is only requested when the per-kernel timings are actually wanted.
        const cl_command_queue_properties qflags =
            verbose() ? CL_QUEUE_PROFILING_ENABLE : 0;
        queue = clCreateCommandQueue(ctx, device, qflags, &err);
        check(err, "clCreateCommandQueue");

        const double t0 = now_ms();
        build_program();
        k_embed = make_kernel("embed_q8");
        k_rms = make_kernel("rmsnorm");
        k_t1 = make_kernel("matmul_q8_t1");
        k_t2 = make_kernel("matmul_q8_t2");
        k_t4 = make_kernel("matmul_q8_t4");
        k_hnr = make_kernel("head_norm_rope");
        k_attn = make_kernel("attention");
        k_swiglu = make_kernel("swiglu");
        k_add = make_kernel("add_inplace");
        k_l2 = make_kernel("l2norm");
        if (verbose()) std::fprintf(stderr, "ocl: program build %.0f ms\n", now_ms() - t0);

        const double t1 = now_ms();
        load_weights(model_path);
        if (verbose()) std::fprintf(stderr, "ocl: pack+upload %.0f ms\n", now_ms() - t1);
    }

    void pick_device() {
        cl_uint np = 0;
        check(clGetPlatformIDs(0, nullptr, &np), "clGetPlatformIDs");
        if (np == 0) throw std::runtime_error("no OpenCL platforms");
        std::vector<cl_platform_id> platforms(np);
        check(clGetPlatformIDs(np, platforms.data(), nullptr), "clGetPlatformIDs");

        for (cl_platform_id p : platforms) {
            cl_uint nd = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) {
                continue;
            }
            std::vector<cl_device_id> devices(nd);
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, devices.data(), nullptr) != CL_SUCCESS) {
                continue;
            }
            platform = p;
            device = devices[0];
            break;
        }
        if (!device) {
            // Fall back to any available device; useful for smoke tests.
            for (cl_platform_id p : platforms) {
                cl_uint nd = 0;
                if (clGetDeviceIDs(p, CL_DEVICE_TYPE_DEFAULT, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
                    std::vector<cl_device_id> devices(nd);
                    if (clGetDeviceIDs(p, CL_DEVICE_TYPE_DEFAULT, nd, devices.data(), nullptr) == CL_SUCCESS) {
                        platform = p;
                        device = devices[0];
                        break;
                    }
                }
            }
        }
        if (!device) throw std::runtime_error("no OpenCL device found");

        char name[256] = {0};
        char version[256] = {0};
        clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(version), version, nullptr);
        std::fprintf(stderr, "opencl: %s (%s)\n", name, version);
    }

    void build_program() {
        const std::string path = std::string(QEMB_KERNEL_DIR) + "/qemb.cl";
        const std::string src = read_text(path);
        const char *p = src.c_str();
        const size_t len = src.size();
        cl_int err = CL_SUCCESS;
        program = clCreateProgramWithSource(ctx, 1, &p, &len, &err);
        check(err, "clCreateProgramWithSource");
        err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size ? log_size : 1, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log.size(), &log[0], nullptr);
            throw std::runtime_error("OpenCL build failed:\n" + log);
        }
    }

    cl_kernel make_kernel(const char *name) {
        cl_int err = CL_SUCCESS;
        cl_kernel k = clCreateKernel(program, name, &err);
        check(err, (std::string("clCreateKernel ") + name).c_str());
        return k;
    }

    // Repack one GGUF Q8_0 matrix into payload + scales and upload both.
    void upload_q8(const gguf::File &f, const std::string &name, QMat &out) {
        const gguf::TensorInfo *t = f.tensor(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        if (t->type != gguf::DType::Q8_0) {
            throw std::runtime_error(name + " is not Q8_0 (this backend needs a Q8_0 GGUF)");
        }
        if (t->n_dims() != 2) throw std::runtime_error(name + " is not a matrix");
        out.cols = static_cast<int>(t->ne[0]);
        out.rows = static_cast<int>(t->ne[1]);
        if (out.cols % 32 != 0) throw std::runtime_error(name + " cols not a multiple of 32");
        out.nblk = out.cols / 32;
        const uint64_t expect = static_cast<uint64_t>(out.rows) * out.nblk * 34;
        if (t->nbytes != expect) throw std::runtime_error(name + " has unexpected Q8_0 size");

        out.ntile = (out.rows + 31) / 32;
        const uint8_t *raw = f.raw(*t);
        // Tile budget covers padding when rows is not a multiple of 32, which
        // happens for the token embedding matrix.
        const size_t tile_elems = static_cast<size_t>(out.ntile) * out.nblk * 512;
        std::vector<uint8_t> lo(tile_elems, 0), hi(tile_elems, 0);
        std::vector<float> st(static_cast<size_t>(out.ntile) * out.nblk * 32, 0.0f);
        // Rows are independent, and this is the whole load-time cost, so it
        // runs across every core rather than one.
        const unsigned hw = std::thread::hardware_concurrency();
        const int nthreads = static_cast<int>(std::min<unsigned>(hw ? hw : 1u, 8u));
        auto repack_rows = [&](int first) {
            for (int r = first; r < out.rows; r += nthreads) {
                const uint8_t *src = raw + static_cast<size_t>(r) * out.nblk * 34;
                const size_t tile = static_cast<size_t>(r / 32);
                const size_t lane = static_cast<size_t>(r % 32);
                for (int b = 0; b < out.nblk; ++b) {
                    const size_t o = ((tile * out.nblk + b) * 32 + lane) * 16;
                    std::memcpy(&lo[o], src + b * 34 + 2, 16);
                    std::memcpy(&hi[o], src + b * 34 + 18, 16);
                    st[((tile * out.nblk + b) * 32) + lane] =
                        f16_to_f32(static_cast<uint16_t>(src[b * 34]) |
                                   (static_cast<uint16_t>(src[b * 34 + 1]) << 8));
                }
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < nthreads; ++t) pool.emplace_back(repack_rows, t);
        repack_rows(0);
        for (std::thread &th : pool) th.join();

        cl_int err = CL_SUCCESS;
        out.lo = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, lo.size(),
                                lo.data(), &err);
        check(err, ("clCreateBuffer " + name + " lo").c_str());
        out.hi = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hi.size(),
                                hi.data(), &err);
        check(err, ("clCreateBuffer " + name + " hi").c_str());
        out.st = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                st.size() * sizeof(float), st.data(), &err);
        check(err, ("clCreateBuffer " + name + " scales").c_str());
    }

    cl_mem upload_f32(const gguf::File &f, const std::string &name) {
        const gguf::TensorInfo *t = f.tensor(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        std::vector<float> v;
        std::string err;
        if (!f.to_f32(*t, v, &err)) throw std::runtime_error(name + ": " + err);
        cl_int e = CL_SUCCESS;
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  v.size() * sizeof(float), v.data(), &e);
        check(e, ("clCreateBuffer " + name).c_str());
        return m;
    }

    void load_weights(const std::string &model_path) {
        gguf::File f;
        std::string err;
        if (!f.open(model_path, &err)) throw std::runtime_error("open: " + err);

        upload_q8(f, "token_embd.weight", tok);
        out_norm = upload_f32(f, "output_norm.weight");
        if (tok.rows < cfg.n_vocab || tok.cols != cfg.n_embd) {
            throw std::runtime_error("token_embd shape does not match the config");
        }

        layers.assign(cfg.n_layers, Layer{});
        for (int i = 0; i < cfg.n_layers; ++i) {
            Layer &L = layers[static_cast<size_t>(i)];
            const std::string p = "blk." + std::to_string(i) + ".";
            upload_q8(f, p + "attn_q.weight", L.q);
            upload_q8(f, p + "attn_k.weight", L.k);
            upload_q8(f, p + "attn_v.weight", L.v);
            upload_q8(f, p + "attn_output.weight", L.o);
            upload_q8(f, p + "ffn_gate.weight", L.gate);
            upload_q8(f, p + "ffn_up.weight", L.up);
            upload_q8(f, p + "ffn_down.weight", L.down);
            L.attn_norm = upload_f32(f, p + "attn_norm.weight");
            L.q_norm = upload_f32(f, p + "attn_q_norm.weight");
            L.k_norm = upload_f32(f, p + "attn_k_norm.weight");
            L.ffn_norm = upload_f32(f, p + "ffn_norm.weight");

            if (L.q.rows != cfg.q_dim() || L.q.cols != cfg.n_embd ||
                L.k.rows != cfg.kv_dim() || L.k.cols != cfg.n_embd ||
                L.v.rows != cfg.kv_dim() || L.v.cols != cfg.n_embd ||
                L.o.rows != cfg.n_embd || L.o.cols != cfg.q_dim() ||
                L.gate.rows != cfg.n_ff || L.gate.cols != cfg.n_embd ||
                L.up.rows != cfg.n_ff || L.up.cols != cfg.n_embd ||
                L.down.rows != cfg.n_embd || L.down.cols != cfg.n_ff) {
                throw std::runtime_error("weight shape mismatch in " + p);
            }
        }
    }

    // In verbose mode each kernel is timed on the device, which serializes the
    // queue but makes the per-stage cost visible.
    void run(cl_kernel k, size_t global, size_t local, const char *name = nullptr) {
        if (!verbose() || !name) {
            check(clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, &local, 0, nullptr, nullptr),
                  "clEnqueueNDRangeKernel");
            return;
        }
        cl_event ev = nullptr;
        check(clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, &local, 0, nullptr, &ev),
              "clEnqueueNDRangeKernel");
        check(clWaitForEvents(1, &ev), "clWaitForEvents");
        cl_ulong t0 = 0, t1 = 0;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
        clReleaseEvent(ev);
        prof[name] += static_cast<double>(t1 - t0) / 1e6;
    }

    // Elementwise kernels guard on `total`, so round the range up to a full
    // work-group instead of requiring a divisible size.
    void run1d(cl_kernel k, int total, size_t local, const char *name = nullptr) {
        const size_t g = ((static_cast<size_t>(total) + local - 1) / local) * local;
        run(k, g, local, name);
    }

    void embed(const std::vector<int32_t> &tokens, std::vector<float> &out) {
        const double t_start = now_ms();
        const int n = static_cast<int>(tokens.size());
        const Config &c = cfg;
        const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim;
        const int QD = c.q_dim(), KD = c.kv_dim(), FF = c.n_ff;
        const int local = 128;

        if (n <= 0) {
            out.assign(static_cast<size_t>(c.embed_dim), 0.0f);
            return;
        }
        if (n > c.max_seq) throw std::runtime_error("input exceeds max_seq");

        auto make = [&](size_t floats) {
            cl_int err = CL_SUCCESS;
            cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE, floats * sizeof(float), nullptr, &err);
            check(err, "clCreateBuffer activation");
            return m;
        };

        // One spare row so a 3-token tail can run on the four-slot GEMM.
        const int nrows = n + 1;
        Buffer x, h, q, k, v, attn, proj, gate, up, down, last;
        x.m = make(static_cast<size_t>(nrows) * E);
        h.m = make(static_cast<size_t>(nrows) * E);
        q.m = make(static_cast<size_t>(nrows) * QD);
        k.m = make(static_cast<size_t>(nrows) * KD);
        v.m = make(static_cast<size_t>(nrows) * KD);
        attn.m = make(static_cast<size_t>(nrows) * QD);
        proj.m = make(static_cast<size_t>(nrows) * E);
        gate.m = make(static_cast<size_t>(nrows) * FF);
        up.m = make(static_cast<size_t>(nrows) * FF);
        down.m = make(static_cast<size_t>(nrows) * E);
        last.m = make(static_cast<size_t>(E));

        Buffer token_buf;
        {
            cl_int err = CL_SUCCESS;
            token_buf.m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         tokens.size() * sizeof(int32_t),
                                         const_cast<int32_t *>(tokens.data()), &err);
            check(err, "clCreateBuffer tokens");
            ++transfers;
        }

        // Token embedding for every position.
        check(clSetKernelArg(k_embed, 0, sizeof(cl_mem), &tok.lo), "arg embed LO");
        check(clSetKernelArg(k_embed, 1, sizeof(cl_mem), &tok.hi), "arg embed HI");
        check(clSetKernelArg(k_embed, 2, sizeof(cl_mem), &tok.st), "arg embed ST");
        check(clSetKernelArg(k_embed, 3, sizeof(cl_mem), &token_buf.m), "arg embed tokens");
        check(clSetKernelArg(k_embed, 4, sizeof(cl_mem), &x.m), "arg embed out");
        check(clSetKernelArg(k_embed, 5, sizeof(int), &E), "arg embed cols");
        run(k_embed, static_cast<size_t>(n) * kEmbedLocal, kEmbedLocal, "embed_q8");

        for (size_t li = 0; li < layers.size(); ++li) {
            Layer &L = layers[li];

            check(clSetKernelArg(k_rms, 0, sizeof(cl_mem), &x.m), "arg rms x");
            check(clSetKernelArg(k_rms, 1, sizeof(cl_mem), &L.attn_norm), "arg rms w");
            check(clSetKernelArg(k_rms, 2, sizeof(cl_mem), &h.m), "arg rms out");
            check(clSetKernelArg(k_rms, 3, sizeof(int), &E), "arg rms n");
            check(clSetKernelArg(k_rms, 4, sizeof(float), &c.rms_eps), "arg rms eps");
            int in_base = 0, out_base = 0;
            check(clSetKernelArg(k_rms, 5, sizeof(int), &in_base), "arg rms in_base");
            check(clSetKernelArg(k_rms, 6, sizeof(int), &out_base), "arg rms out_base");
            run(k_rms, static_cast<size_t>(n) * local, local, "rmsnorm");

            // One lane per output row: the sweep of the weights yields the
            // finished row directly, so there is no partial buffer to reduce.
            auto matmul_tokens = [&](QMat &w, cl_mem src, cl_mem dst) {
                for (int t0 = 0; t0 < n; t0 += kTokChunk) {
                    const int nt = std::min(kTokChunk, n - t0);
                    // Three tokens ride the four-slot kernel with a slack token;
                    // the activation buffers are allocated with one spare row.
                    cl_kernel k = nt == 1 ? k_t1 : (nt == 2 ? k_t2 : k_t4);
                    check(clSetKernelArg(k, 0, sizeof(cl_mem), &w.lo), "arg mm LO");
                    check(clSetKernelArg(k, 1, sizeof(cl_mem), &w.hi), "arg mm HI");
                    check(clSetKernelArg(k, 2, sizeof(cl_mem), &w.st), "arg mm ST");
                    check(clSetKernelArg(k, 3, sizeof(cl_mem), &src), "arg mm x");
                    check(clSetKernelArg(k, 4, sizeof(cl_mem), &dst), "arg mm y");
                    check(clSetKernelArg(k, 5, sizeof(int), &w.rows), "arg mm rows");
                    check(clSetKernelArg(k, 6, sizeof(int), &w.nblk), "arg mm nblk");
                    check(clSetKernelArg(k, 7, sizeof(int), &t0), "arg mm tok_off");
                    run(k, static_cast<size_t>(w.rows), kMmLocal, "matmul_q8");
                }
            };

            matmul_tokens(L.q, h.m, q.m);
            matmul_tokens(L.k, h.m, k.m);
            matmul_tokens(L.v, h.m, v.m);

            // Per-head QK-norm + RoPE.
            auto hnr = [&](cl_mem vec, cl_mem w, int heads) {
                check(clSetKernelArg(k_hnr, 0, sizeof(cl_mem), &vec), "arg hnr v");
                check(clSetKernelArg(k_hnr, 1, sizeof(cl_mem), &w), "arg hnr w");
                check(clSetKernelArg(k_hnr, 2, sizeof(int), &heads), "arg hnr heads");
                check(clSetKernelArg(k_hnr, 3, sizeof(int), &D), "arg hnr D");
                check(clSetKernelArg(k_hnr, 4, sizeof(float), &c.rms_eps), "arg hnr eps");
                check(clSetKernelArg(k_hnr, 5, sizeof(float), &c.rope_theta), "arg hnr theta");
                run(k_hnr, static_cast<size_t>(n) * heads * local, local, "head_norm_rope");
            };
            hnr(q.m, L.q_norm, H);
            hnr(k.m, L.k_norm, HK);

            // Attention.
            const size_t lmem = static_cast<size_t>(n) * sizeof(float) + static_cast<size_t>(D) * sizeof(float);
            check(clSetKernelArg(k_attn, 0, sizeof(cl_mem), &q.m), "arg attn q");
            check(clSetKernelArg(k_attn, 1, sizeof(cl_mem), &k.m), "arg attn k");
            check(clSetKernelArg(k_attn, 2, sizeof(cl_mem), &v.m), "arg attn v");
            check(clSetKernelArg(k_attn, 3, sizeof(cl_mem), &attn.m), "arg attn out");
            check(clSetKernelArg(k_attn, 4, sizeof(int), &n), "arg attn n");
            check(clSetKernelArg(k_attn, 5, sizeof(int), &H), "arg attn H");
            check(clSetKernelArg(k_attn, 6, sizeof(int), &HK), "arg attn HK");
            check(clSetKernelArg(k_attn, 7, sizeof(int), &D), "arg attn D");
            check(clSetKernelArg(k_attn, 8, lmem, nullptr), "arg attn scores");
            check(clSetKernelArg(k_attn, 9, static_cast<size_t>(D) * sizeof(float), nullptr),
                  "arg attn red");
            run(k_attn, static_cast<size_t>(n) * H * static_cast<size_t>(D),
                static_cast<size_t>(D), "attention");

            // Output projection, then residual.
            matmul_tokens(L.o, attn.m, proj.m);
            check(clSetKernelArg(k_add, 0, sizeof(cl_mem), &x.m), "arg add dst");
            check(clSetKernelArg(k_add, 1, sizeof(cl_mem), &proj.m), "arg add src");
            int total = n * E;
            check(clSetKernelArg(k_add, 2, sizeof(int), &total), "arg add total");
            run1d(k_add, total, local, "add");

            // Feed-forward norm + SwiGLU.
            check(clSetKernelArg(k_rms, 0, sizeof(cl_mem), &x.m), "arg rms x");
            check(clSetKernelArg(k_rms, 1, sizeof(cl_mem), &L.ffn_norm), "arg rms w");
            check(clSetKernelArg(k_rms, 2, sizeof(cl_mem), &h.m), "arg rms out");
            check(clSetKernelArg(k_rms, 3, sizeof(int), &E), "arg rms n");
            check(clSetKernelArg(k_rms, 4, sizeof(float), &c.rms_eps), "arg rms eps");
            check(clSetKernelArg(k_rms, 5, sizeof(int), &in_base), "arg rms in_base");
            check(clSetKernelArg(k_rms, 6, sizeof(int), &out_base), "arg rms out_base");
            run(k_rms, static_cast<size_t>(n) * local, local, "rmsnorm");

            matmul_tokens(L.gate, h.m, gate.m);
            matmul_tokens(L.up, h.m, up.m);
            int gtotal = n * FF;
            check(clSetKernelArg(k_swiglu, 0, sizeof(cl_mem), &gate.m), "arg swiglu gate");
            check(clSetKernelArg(k_swiglu, 1, sizeof(cl_mem), &up.m), "arg swiglu up");
            check(clSetKernelArg(k_swiglu, 2, sizeof(int), &gtotal), "arg swiglu total");
            run1d(k_swiglu, gtotal, local, "swiglu");

            matmul_tokens(L.down, gate.m, down.m);
            check(clSetKernelArg(k_add, 0, sizeof(cl_mem), &x.m), "arg add dst");
            check(clSetKernelArg(k_add, 1, sizeof(cl_mem), &down.m), "arg add src");
            check(clSetKernelArg(k_add, 2, sizeof(int), &total), "arg add total");
            run1d(k_add, total, local, "add");
        }

        // Last-token output norm, then L2 normalize on the GPU.
        int in_base = n - 1, out_base = 0;
        check(clSetKernelArg(k_rms, 0, sizeof(cl_mem), &x.m), "arg final rms x");
        check(clSetKernelArg(k_rms, 1, sizeof(cl_mem), &out_norm), "arg final rms w");
        check(clSetKernelArg(k_rms, 2, sizeof(cl_mem), &last.m), "arg final rms out");
        check(clSetKernelArg(k_rms, 3, sizeof(int), &E), "arg final rms n");
        check(clSetKernelArg(k_rms, 4, sizeof(float), &c.rms_eps), "arg final rms eps");
        check(clSetKernelArg(k_rms, 5, sizeof(int), &in_base), "arg final rms in_base");
        check(clSetKernelArg(k_rms, 6, sizeof(int), &out_base), "arg final rms out_base");
        run(k_rms, static_cast<size_t>(local), local, "rmsnorm");

        check(clSetKernelArg(k_l2, 0, sizeof(cl_mem), &last.m), "arg l2 v");
        check(clSetKernelArg(k_l2, 1, sizeof(int), &E), "arg l2 n");
        run(k_l2, static_cast<size_t>(local), local, "l2norm");

        out.resize(static_cast<size_t>(E));
        check(clEnqueueReadBuffer(queue, last.m, CL_TRUE, 0, static_cast<size_t>(E) * sizeof(float),
                                  out.data(), 0, nullptr, nullptr),
              "clEnqueueReadBuffer");
        ++transfers;
        out.resize(static_cast<size_t>(c.embed_dim));

        if (verbose()) {
            const double ms = now_ms() - t_start;
            std::fprintf(stderr, "ocl: forward n=%d %.2f ms (%.1f tok/s) transfers=%ld\n", n, ms,
                         n * 1000.0 / ms, transfers);
            for (const auto &kv : prof) {
                std::fprintf(stderr, "  %-14s %8.1f ms\n", kv.first.c_str(), kv.second);
            }
            prof.clear();
        }
    }
};

Engine *g_engine = nullptr;

Engine &engine_for(const Model &m) {
    static std::string path;
    if (!g_engine) {
        path = m.path;
        g_engine = new Engine(path, m.cfg);
    } else if (path != m.path) {
        throw std::runtime_error("one OpenCL model per process");
    }
    return *g_engine;
}

}  // namespace

void embed(const Model &m, const std::vector<int32_t> &tokens, std::vector<float> &out) {
    engine_for(m).embed(tokens, out);
}

}  // namespace qwen3
