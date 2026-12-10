#pragma once
// Qwen3-Embedding-0.6B: config, tensor lookup, and the forward-pass contract.
// Architecture: 28 pre-norm decoder blocks, GQA (16 q heads, 8 kv heads),
// head_dim 128, RMSNorm, RoPE, SwiGLU, per-head QK-norm, last-token pooling.

#include <string>
#include <vector>

#include "gguf.h"

namespace qwen3 {

struct Config {
    int n_layers = 28;
    int n_embd = 1024;
    int n_head = 16;
    int n_head_kv = 8;
    int n_ff = 3072;
    int n_vocab = 151669;
    int head_dim = 128;
    int max_seq = 4096;  // runtime cap; model supports 32768
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-6f;
    int embed_dim = 1024;

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int kv_group() const { return n_head / n_head_kv; }

    static bool from_gguf(const gguf::File &f, Config &out, std::string *err);
};

// One decoded weight matrix, row-major [out_rows][in_cols] in fp32.
struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<float> w;
    float at(int r, int c) const { return w[static_cast<size_t>(r) * cols + c]; }
};

struct Layer {
    Matrix attn_norm;    // [n_embd]
    Matrix attn_q;       // [q_dim, n_embd]
    Matrix attn_k;       // [kv_dim, n_embd]
    Matrix attn_v;       // [kv_dim, n_embd]
    Matrix attn_q_norm;  // [head_dim] per-head RMSNorm
    Matrix attn_k_norm;  // [head_dim] per-head RMSNorm
    Matrix attn_output;  // [n_embd, q_dim]
    Matrix ffn_norm;     // [n_embd]
    Matrix ffn_gate;     // [n_ff, n_embd]
    Matrix ffn_up;       // [n_ff, n_embd]
    Matrix ffn_down;     // [n_embd, n_ff]
};

struct Model {
    Config cfg;
    std::string path;   // GGUF the config came from (used by the GPU backend)
    Matrix token_embd;  // [n_vocab, n_embd], tied to the output head
    Matrix output_norm;
    std::vector<Layer> layers;

    // Load only the config. The OpenCL backend reads the quantized tensors
    // itself, so it does not need the 2.4 GB fp32 copy.
    bool load_config(const std::string &file, std::string *err);

    // Load every tensor as fp32. This is the reference path (~2.4 GB RAM).
    bool load(const std::string &file, std::string *err);
};

// Embed one token sequence. Result has cfg.embed_dim floats, L2-normalized.
// `last_pos` is the index of the final real token (for last-token pooling).
void embed(const Model &m, const std::vector<int32_t> &tokens, std::vector<float> &out);

}  // namespace qwen3
