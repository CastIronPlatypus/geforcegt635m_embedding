#include "model.h"

#include <cstdio>
#include <cstring>
#include <utility>

namespace qwen3 {

bool Config::from_gguf(const gguf::File &f, Config &c, std::string *err) {
    const std::string arch = f.arch();
    if (arch != "qwen3" && arch != "qwen3embedding") {
        if (err) *err = "unexpected architecture: " + arch;
        return false;
    }
    auto I = [&](const char *k, int d) { return static_cast<int>(f.meta_i64(arch + "." + k, d)); };
    c.n_layers = I("block_count", c.n_layers);
    c.n_embd = I("embedding_length", c.n_embd);
    c.n_head = I("attention.head_count", c.n_head);
    c.n_head_kv = I("attention.head_count_kv", c.n_head_kv);
    c.n_ff = I("feed_forward_length", c.n_ff);
    c.head_dim = I("attention.key_length", c.n_embd / c.n_head);
    c.rope_theta = static_cast<float>(f.meta_f64(arch + ".rope.freq_base", c.rope_theta));
    c.rms_eps = static_cast<float>(f.meta_f64(arch + ".attention.layer_norm_rms_epsilon", c.rms_eps));

    const auto toks = f.meta_strs("tokenizer.ggml.tokens");
    c.n_vocab = static_cast<int>(toks.size());

    if (c.n_head <= 0 || c.n_head_kv <= 0 || c.head_dim <= 0 || c.n_embd <= 0 ||
        c.n_ff <= 0 || c.n_layers <= 0) {
        if (err) *err = "invalid model dimensions";
        return false;
    }
    if (c.n_head % c.n_head_kv != 0) {
        if (err) *err = "n_head is not a multiple of n_head_kv";
        return false;
    }
    if (c.head_dim % 2 != 0) {
        if (err) *err = "head_dim must be even for RoPE";
        return false;
    }
    // Note: q_dim() (n_head * head_dim) is deliberately not tied to n_embd.
    // Qwen3-0.6B has n_embd=1024 with 16 heads * head_dim 128 = 2048, and the
    // attention output projection maps 2048 back down to 1024.
    return true;
}

namespace {

bool load_matrix(const gguf::File &f, const std::string &name, Matrix &out, std::string *err) {
    const gguf::TensorInfo *t = f.tensor(name);
    if (!t) {
        if (err) *err = "missing tensor: " + name;
        return false;
    }
    std::vector<float> buf;
    if (!f.to_f32(*t, buf, err)) return false;
    const int dims = t->n_dims();
    if (dims == 1) {
        out.rows = 1;
        out.cols = static_cast<int>(t->ne[0]);
    } else if (dims == 2) {
        out.cols = static_cast<int>(t->ne[0]);
        out.rows = static_cast<int>(t->ne[1]);
    } else {
        if (err) *err = "unexpected rank for " + name;
        return false;
    }
    if (buf.size() != static_cast<size_t>(out.rows) * out.cols) {
        if (err) *err = "size mismatch for " + name;
        return false;
    }
    out.w = std::move(buf);
    return true;
}

}  // namespace

bool Model::load_config(const std::string &file, std::string *err) {
    gguf::File f;
    if (!f.open(file, err)) return false;
    if (!Config::from_gguf(f, cfg, err)) return false;
    path = file;
    return true;
}

bool Model::load(const std::string &file, std::string *err) {
    if (!load_config(file, err)) return false;

    gguf::File f;
    if (!f.open(file, err)) return false;

    if (!load_matrix(f, "token_embd.weight", token_embd, err)) return false;
    if (!load_matrix(f, "output_norm.weight", output_norm, err)) return false;

    layers.assign(cfg.n_layers, Layer{});
    for (int i = 0; i < cfg.n_layers; ++i) {
        Layer &L = layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        const std::pair<const char *, Matrix *> items[] = {
            {"attn_norm.weight", &L.attn_norm},
            {"attn_q.weight", &L.attn_q},
            {"attn_k.weight", &L.attn_k},
            {"attn_v.weight", &L.attn_v},
            {"attn_q_norm.weight", &L.attn_q_norm},
            {"attn_k_norm.weight", &L.attn_k_norm},
            {"attn_output.weight", &L.attn_output},
            {"ffn_norm.weight", &L.ffn_norm},
            {"ffn_gate.weight", &L.ffn_gate},
            {"ffn_up.weight", &L.ffn_up},
            {"ffn_down.weight", &L.ffn_down},
        };
        for (const auto &it : items) {
            if (!load_matrix(f, p + it.first, *it.second, err)) return false;
        }
    }
    return true;
}

}  // namespace qwen3
