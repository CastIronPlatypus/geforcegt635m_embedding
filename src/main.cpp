#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

namespace {

void print_embedding(const std::vector<float> &v) {
    double norm = 0.0;
    for (float f : v) norm += double(f) * f;
    std::printf("dim=%zu l2=%.6f\n", v.size(), std::sqrt(norm));
    std::printf("head:");
    for (int i = 0; i < 8 && i < static_cast<int>(v.size()); ++i) std::printf(" %.6f", v[i]);
    std::printf("\n");
    // Cheap stable fingerprint: dot with a fixed pattern.
    double h = 0.0;
    for (size_t i = 0; i < v.size(); ++i) h += v[i] * std::sin(double(i + 1) * 0.001);
    std::printf("fingerprint=%.6f\n", h);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.gguf \"text to embed\" [text2 ...]\n", argv[0]);
        return 2;
    }
    gguf::File probe;
    std::string err;
    tok::Tokenizer tok;
    {
        if (!probe.open(argv[1], &err)) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        if (!tok.load(probe, &err)) {
            std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
            return 1;
        }
    }

    qwen3::Model model;
    auto t0 = std::chrono::steady_clock::now();
#ifdef QEMB_OCL
    const bool loaded = model.load_config(argv[1], &err);
#else
    const bool loaded = model.load(argv[1], &err);
#endif
    if (!loaded) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    const qwen3::Config &c = model.cfg;
    std::fprintf(stderr, "loaded in %.2fs: layers=%d embd=%d heads=%d/%d ff=%d vocab=%d\n",
                 std::chrono::duration<double>(t1 - t0).count(), c.n_layers, c.n_embd, c.n_head,
                 c.n_head_kv, c.n_ff, c.n_vocab);

    try {
    for (int a = 2; a < argc; ++a) {
        const std::string text = argv[a];
        const std::vector<int32_t> ids = tok.encode(text);
        std::printf("--- \"%s\"\n", text.c_str());
        std::printf("tokens=%zu:", ids.size());
        for (int32_t id : ids) std::printf(" %d", id);
        std::printf("\n");
        std::printf("roundtrip=\"%s\"\n", tok.decode(ids).c_str());

        std::vector<float> emb;
        auto s0 = std::chrono::steady_clock::now();
        qwen3::embed(model, ids, emb);
        auto s1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        print_embedding(emb);
        std::printf("time=%.1fms (%.1f tok/s)\n", ms, ids.size() * 1000.0 / ms);
    }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "embed: %s\n", e.what());
        return 1;
    }
    return 0;
}
