// Qwen2/Qwen3 byte-level BPE tokenizer.
//
// Mirrors the reference implementation (HF tokenizers, "qwen2" pre-tokenizer):
//   1. GPT-2 byte<->unicode escape table.
//   2. A GPT-2 style split regex, applied over UTF-8 codepoints.
//   3. Greedy lowest-rank byte-pair merges inside each pre-token.
//
// The split pattern, in alternation order:
//   '(?:[sdmt]|ll|ve|re)                     contraction
//   [^\r\n\p{L}\p{N}]?\p{L}+                 optional one non-word char + letters
//   \p{N}                                    a single number char
//    ?[^\s\p{L}\p{N}]+[\r\n]*                optional space + punctuation run + newlines
//   \s*[\r\n]+                               whitespace ending in a newline
//   \s+(?!\S)                                trailing whitespace
//   \s+                                      any whitespace run

#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstddef>

namespace tok {
namespace {

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Length in bytes of the UTF-8 sequence that starts with byte c (1 on bad input).
size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

struct Cp {
    uint32_t cp;
    size_t off;  // byte offset in the source string
    size_t len;  // byte length
};

std::vector<Cp> decode_utf8(const std::string &text) {
    std::vector<Cp> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        const size_t l = std::min(utf8_len(c), text.size() - i);
        uint32_t cp = 0;
        if (l == 1) {
            cp = c;
        } else if (l == 2) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
        } else if (l == 3) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(text[i + 2]) & 0x3F);
        } else {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(text[i + 3]) & 0x3F);
        }
        out.push_back(Cp{cp, i, l});
        i += l;
    }
    return out;
}

// GPT-2 bytes_to_unicode: every byte becomes one printable codepoint.
struct ByteMap {
    std::string esc[256];
    std::unordered_map<uint32_t, uint8_t> back;

    ByteMap() {
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            esc[bs[i]] = utf8_encode(static_cast<uint32_t>(cs[i]));
            back[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
    }
};

const ByteMap &byte_map() {
    static const ByteMap m;
    return m;
}

uint32_t lower_ascii(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    return c;
}

bool is_letter(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (c == 0x00AA || c == 0x00B5 || c == 0x00BA) return true;
    if (c >= 0x00C0 && c <= 0x00D6) return true;
    if (c >= 0x00D8 && c <= 0x00F6) return true;
    if (c >= 0x00F8 && c <= 0x02FF) return true;  // Latin extended, IPA
    if (c >= 0x0370 && c <= 0x03FF) return true;  // Greek
    if (c >= 0x0400 && c <= 0x052F) return true;  // Cyrillic
    if (c >= 0x0531 && c <= 0x0587) return true;  // Armenian
    if (c >= 0x0591 && c <= 0x05F4) return true;  // Hebrew
    if (c >= 0x0620 && c <= 0x06D3) return true;  // Arabic
    if (c >= 0x0904 && c <= 0x0939) return true;  // Devanagari
    if (c >= 0x093D && c <= 0x0944) return true;
    if (c >= 0x0950 && c <= 0x0961) return true;
    if (c >= 0x0E01 && c <= 0x0E3A) return true;  // Thai
    if (c >= 0x0E40 && c <= 0x0E4E) return true;
    if (c >= 0x1E00 && c <= 0x1FFF) return true;
    if (c >= 0x3041 && c <= 0x30FF) return true;  // kana
    if (c >= 0x3400 && c <= 0x4DBF) return true;  // CJK ext A
    if (c >= 0x4E00 && c <= 0x9FFF) return true;  // CJK
    if (c >= 0xA000 && c <= 0xA4CF) return true;  // Yi
    if (c >= 0xAC00 && c <= 0xD7A3) return true;  // Hangul
    if (c >= 0xF900 && c <= 0xFAFF) return true;
    if (c >= 0xFF21 && c <= 0xFF3A) return true;  // fullwidth
    if (c >= 0xFF41 && c <= 0xFF5A) return true;
    if (c >= 0x20000 && c <= 0x2FA1F) return true;  // CJK ext B+
    return false;
}

bool is_number(uint32_t c) {
    if (c >= '0' && c <= '9') return true;
    if (c >= 0x0660 && c <= 0x0669) return true;  // Arabic-Indic
    if (c >= 0x06F0 && c <= 0x06F9) return true;
    if (c >= 0x0966 && c <= 0x096F) return true;  // Devanagari
    if (c >= 0x0E50 && c <= 0x0E59) return true;  // Thai
    if (c >= 0xFF10 && c <= 0xFF19) return true;  // fullwidth
    return false;
}

bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

bool is_space(uint32_t c) {
    switch (c) {
        case ' ':
        case '\t':
        case '\n':
        case '\v':
        case '\f':
        case '\r':
        case 0x0085:
        case 0x00A0:
        case 0x1680:
        case 0x2028:
        case 0x2029:
        case 0x202F:
        case 0x205F:
        case 0x3000:
            return true;
        default:
            return c >= 0x2000 && c <= 0x200A;
    }
}

// [^\s\p{L}\p{N}]
bool is_punct_class(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

}  // namespace

bool Tokenizer::load(const gguf::File &f, std::string *err) {
    const gguf::Value *tokens = f.meta("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != gguf::Type::Arr || tokens->arr.empty()) {
        if (err) *err = "tokenizer.ggml.tokens missing or empty";
        return false;
    }

    id_to_token.clear();
    token_to_id.clear();
    merge_rank.clear();

    id_to_token.reserve(tokens->arr.size());
    for (size_t i = 0; i < tokens->arr.size(); ++i) {
        const std::string &s = tokens->arr[i].s;
        id_to_token.push_back(s);
        token_to_id.emplace(s, static_cast<int32_t>(i));
    }

    if (const gguf::Value *merges = f.meta("tokenizer.ggml.merges")) {
        if (merges->type == gguf::Type::Arr) {
            merge_rank.reserve(merges->arr.size());
            for (size_t i = 0; i < merges->arr.size(); ++i)
                merge_rank.emplace(merges->arr[i].s, static_cast<int32_t>(i));
        }
    }

    pre = f.meta_str("tokenizer.ggml.pre", "");
    eos_id = static_cast<int32_t>(f.meta_i64("tokenizer.ggml.eos_token_id", 151645));
    pad_id = static_cast<int32_t>(f.meta_i64("tokenizer.ggml.padding_token_id", 151643));

    if (token_to_id.empty()) {
        if (err) *err = "token vocabulary is empty";
        return false;
    }
    return true;
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string &text) const {
    std::vector<std::string> out;
    const std::vector<Cp> cps = decode_utf8(text);
    const size_t n = cps.size();
    size_t i = 0;

    while (i < n) {
        size_t take = 0;
        const uint32_t c0 = cps[i].cp;

        // 1. contraction: '(?:[sdmt]|ll|ve|re), case-insensitive
        if (c0 == '\'') {
            if (i + 1 < n) {
                const uint32_t a = lower_ascii(cps[i + 1].cp);
                if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                    take = 2;
                } else if (i + 2 < n) {
                    const uint32_t b = lower_ascii(cps[i + 2].cp);
                    if ((a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e'))
                        take = 3;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (take == 0) {
            if (is_letter(c0)) {
                take = 1;
                while (i + take < n && is_letter(cps[i + take].cp)) ++take;
            } else if (!is_newline(c0) && !is_number(c0) && i + 1 < n && is_letter(cps[i + 1].cp)) {
                take = 2;  // the optional single char is consumed
                while (i + take < n && is_letter(cps[i + take].cp)) ++take;
            }
        }

        // 3. \p{N} (one codepoint)
        if (take == 0 && is_number(c0)) take = 1;

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (take == 0) {
            size_t j = SIZE_MAX;
            if (c0 == ' ') {
                if (i + 1 < n) j = i + 1;
            } else if (is_punct_class(c0)) {
                j = i;
            }
            if (j != SIZE_MAX && j < n && is_punct_class(cps[j].cp)) {
                size_t k = j;
                while (k < n && is_punct_class(cps[k].cp)) ++k;
                while (k < n && is_newline(cps[k].cp)) ++k;
                take = k - i;
            }
        }

        // Whitespace alternatives need the run length.
        size_t run_end = i;
        while (run_end < n && is_space(cps[run_end].cp)) ++run_end;

        // 5. \s*[\r\n]+ : longest whitespace run that ends in a newline
        if (take == 0 && run_end > i) {
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < run_end; ++k)
                if (is_newline(cps[k].cp)) last_nl = k;
            if (last_nl != SIZE_MAX) take = last_nl + 1 - i;
        }

        // 6. \s+(?!\S) : greedy run, backtrack one char if a non-space follows
        if (take == 0 && run_end > i) {
            const size_t len = run_end - i;
            if (run_end == n) {
                take = len;
            } else if (len >= 2) {
                take = len - 1;
            }
        }

        // 7. \s+
        if (take == 0 && run_end > i) take = run_end - i;

        if (take == 0) take = 1;  // unreachable, keeps the loop total

        const size_t start_byte = cps[i].off;
        const size_t end_cp = i + take - 1;
        const size_t end_byte = cps[end_cp].off + cps[end_cp].len;
        out.emplace_back(text.substr(start_byte, end_byte - start_byte));
        i += take;
    }
    return out;
}

std::vector<int32_t> Tokenizer::bpe(const std::string &piece) const {
    std::vector<int32_t> out;
    if (piece.empty()) return out;

    const ByteMap &bm = byte_map();

    // Escape the raw bytes into the vocabulary's unicode alphabet.
    std::string esc;
    esc.reserve(piece.size() * 2);
    for (unsigned char c : piece) esc += bm.esc[c];

    // One symbol per escaped codepoint.
    std::vector<std::string> syms;
    syms.reserve(esc.size());
    for (size_t i = 0; i < esc.size();) {
        const size_t l = utf8_len(static_cast<unsigned char>(esc[i]));
        syms.push_back(esc.substr(i, l));
        i += l;
    }

    // Repeatedly merge the adjacent pair with the lowest rank.
    while (syms.size() > 1) {
        int32_t best_rank = INT32_MAX;
        size_t best = SIZE_MAX;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const auto it = merge_rank.find(syms[i] + " " + syms[i + 1]);
            if (it != merge_rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best = i;
            }
        }
        if (best == SIZE_MAX) break;
        syms[best] += syms[best + 1];
        syms.erase(syms.begin() + static_cast<long>(best) + 1);
    }

    // Symbols to ids, with a per-codepoint fallback.
    for (const std::string &s : syms) {
        const auto it = token_to_id.find(s);
        if (it != token_to_id.end()) {
            out.push_back(it->second);
            continue;
        }
        for (size_t i = 0; i < s.size();) {
            const size_t l = utf8_len(static_cast<unsigned char>(s[i]));
            const auto jt = token_to_id.find(s.substr(i, l));
            if (jt != token_to_id.end())
                out.push_back(jt->second);
            i += l;
        }
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(const std::string &text, bool add_special) const {
    std::vector<int32_t> ids;
    for (const std::string &piece : pre_tokenize(text)) {
        const std::vector<int32_t> part = bpe(piece);
        ids.insert(ids.end(), part.begin(), part.end());
    }
    // Qwen has no BOS, but its tokenizer post-processor appends <|endoftext|>.
    if (add_special && eos_id >= 0) ids.push_back(eos_id);
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
    const ByteMap &bm = byte_map();
    std::string raw;
    raw.reserve(ids.size() * 4);

    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token.size()) continue;
        const std::string &s = id_to_token[static_cast<size_t>(id)];
        if (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' && s.back() == '>')
            continue;  // special token
        for (size_t i = 0; i < s.size();) {
            const size_t l = utf8_len(static_cast<unsigned char>(s[i]));
            if (l == 1) {
                const auto it = bm.back.find(static_cast<uint32_t>(static_cast<unsigned char>(s[i])));
                if (it != bm.back.end()) {
                    raw.push_back(static_cast<char>(it->second));
                } else {
                    raw.push_back(s[i]);
                }
            } else {
                const std::vector<Cp> cps = decode_utf8(s.substr(i, l));
                if (!cps.empty()) {
                    const auto it = bm.back.find(cps[0].cp);
                    if (it != bm.back.end())
                        raw.push_back(static_cast<char>(it->second));
                    else
                        raw.append(s, i, l);
                }
            }
            i += l;
        }
    }
    return raw;
}

}  // namespace tok
