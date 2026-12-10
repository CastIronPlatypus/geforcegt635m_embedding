// Reference fp32 forward pass. Slow, obvious, and easy to check against
// llama.cpp. Everything the GPU version must reproduce lives here.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "model.h"

namespace qwen3 {
namespace {

// y = W x, treating the 1-row bias-free norms as matrices of shape [1, cols].
void matvec(const Matrix &W, const float *x, float *y) {
    const int R = W.rows, C = W.cols;
    for (int r = 0; r < R; ++r) {
        const float *row = &W.w[static_cast<size_t>(r) * C];
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) acc += row[c] * x[c];
        y[r] = acc;
    }
}

// Multi-token: Y[n][r] = sum_c W[r][c] * X[n][c].
void matmul(const Matrix &W, const float *X, int n, float *Y) {
    const int R = W.rows, C = W.cols;
    for (int i = 0; i < n; ++i) {
        matvec(W, X + static_cast<size_t>(i) * C, Y + static_cast<size_t>(i) * R);
    }
}

void rms_norm(const float *x, const float *w, int n, float eps, float *out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// NeoX-style RoPE: element i and i + head_dim/2 form a pair.
void rope(float *v, int n_heads, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *p = v + static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const float freq = std::pow(theta, -2.0f * i / static_cast<float>(head_dim));
            const float a = pos * freq;
            const float c = std::cos(a), s = std::sin(a);
            const float x0 = p[i], x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
    }
}

}  // namespace

void embed(const Model &m, const std::vector<int32_t> &tokens, std::vector<float> &out) {
    const Config &c = m.cfg;
    const int n = static_cast<int>(tokens.size());
    const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim;
    const int QD = H * D, KD = HK * D, FF = c.n_ff;
    const int group = H / HK;

    if (n <= 0) {
        out.assign(E, 0.0f);
        return;
    }

    std::vector<float> x(static_cast<size_t>(n) * E);
    for (int i = 0; i < n; ++i) {
        const int32_t id = tokens[i];
        std::memcpy(&x[static_cast<size_t>(i) * E], &m.token_embd.w[static_cast<size_t>(id) * E],
                    sizeof(float) * E);
    }

    std::vector<float> h(static_cast<size_t>(n) * E);
    std::vector<float> q(static_cast<size_t>(n) * QD), k(static_cast<size_t>(n) * KD),
        v(static_cast<size_t>(n) * KD), attn(static_cast<size_t>(n) * QD);
    std::vector<float> gate(static_cast<size_t>(n) * FF), up(static_cast<size_t>(n) * FF),
        ff(static_cast<size_t>(n) * FF);
    std::vector<float> proj(QD);
    std::vector<float> scores(n);

    for (const Layer &L : m.layers) {
        for (int i = 0; i < n; ++i) {
            rms_norm(&x[static_cast<size_t>(i) * E], L.attn_norm.w.data(), E, c.rms_eps,
                     &h[static_cast<size_t>(i) * E]);
        }
        matmul(L.attn_q, h.data(), n, q.data());
        matmul(L.attn_k, h.data(), n, k.data());
        matmul(L.attn_v, h.data(), n, v.data());

        // Per-head RMSNorm on Q and K, then RoPE.
        for (int i = 0; i < n; ++i) {
            float *qi = &q[static_cast<size_t>(i) * QD];
            float *ki = &k[static_cast<size_t>(i) * KD];
            for (int hh = 0; hh < H; ++hh)
                rms_norm(qi + hh * D, L.attn_q_norm.w.data(), D, c.rms_eps, qi + hh * D);
            for (int hh = 0; hh < HK; ++hh)
                rms_norm(ki + hh * D, L.attn_k_norm.w.data(), D, c.rms_eps, ki + hh * D);
            rope(qi, H, D, i, c.rope_theta);
            rope(ki, HK, D, i, c.rope_theta);
        }

        // Causal attention, scale 1/sqrt(D).
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int i = 0; i < n; ++i) {
            for (int hh = 0; hh < H; ++hh) {
                const int kvh = hh / group;
                const float *qi = &q[(static_cast<size_t>(i) * H + hh) * D];
                for (int j = 0; j <= i; ++j) {
                    const float *kj = &k[(static_cast<size_t>(j) * HK + kvh) * D];
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += qi[d] * kj[d];
                    scores[j] = acc * scale;
                }
                float mx = -INFINITY;
                for (int j = 0; j <= i; ++j) mx = std::max(mx, scores[j]);
                float sum = 0.0f;
                for (int j = 0; j <= i; ++j) {
                    scores[j] = std::exp(scores[j] - mx);
                    sum += scores[j];
                }
                float *o = &attn[(static_cast<size_t>(i) * H + hh) * D];
                std::memset(o, 0, sizeof(float) * D);
                for (int j = 0; j <= i; ++j) {
                    const float p = scores[j] / sum;
                    const float *vj = &v[(static_cast<size_t>(j) * HK + kvh) * D];
                    for (int d = 0; d < D; ++d) o[d] += p * vj[d];
                }
            }
        }

        // Projection out of attention, residual add. The matvec cannot be
        // in-place: row r overwrites inputs that rows r+1 still need.
        for (int i = 0; i < n; ++i) {
            float *oi = &attn[static_cast<size_t>(i) * QD];
            matvec(L.attn_output, oi, proj.data());
            for (int e = 0; e < E; ++e) x[static_cast<size_t>(i) * E + e] += proj[e];
        }

        // SwiGLU feed-forward, residual add.
        for (int i = 0; i < n; ++i) {
            rms_norm(&x[static_cast<size_t>(i) * E], L.ffn_norm.w.data(), E, c.rms_eps,
                     &h[static_cast<size_t>(i) * E]);
        }
        matmul(L.ffn_gate, h.data(), n, gate.data());
        matmul(L.ffn_up, h.data(), n, up.data());
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
        matmul(L.ffn_down, gate.data(), n, ff.data());
        for (int i = 0; i < n; ++i) {
            for (int e = 0; e < E; ++e) x[static_cast<size_t>(i) * E + e] += ff[static_cast<size_t>(i) * E + e];
        }
    }

    // Final norm on the last token, then L2 normalize.
    std::vector<float> last(E);
    const float *xl = &x[static_cast<size_t>(n - 1) * E];
    rms_norm(xl, m.output_norm.w.data(), E, c.rms_eps, last.data());

    double ss = 0.0;
    for (int i = 0; i < E; ++i) ss += double(last[i]) * last[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss));
    out.resize(E);
    for (int i = 0; i < E; ++i) out[i] = last[i] * inv;
}

}  // namespace qwen3
