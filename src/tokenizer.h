#pragma once
// Qwen2/Qwen3 byte-level BPE, read straight from the GGUF vocabulary.
// No external dependency: byte<->unicode table, merge ranks, GPT-2 style
// pre-tokenization with the "qwen2" split pattern.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace tok {

struct Tokenizer {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    // "A B" -> rank, lower rank wins.
    std::unordered_map<std::string, int32_t> merge_rank;
    int32_t eos_id = 151645;
    int32_t pad_id = 151643;
    std::string pre;  // tokenizer.ggml.pre, expected "qwen2"

    bool load(const gguf::File &f, std::string *err);

    // Qwen3-Embedding appends <|endoftext|> (EOS) after the text and adds no BOS.
    std::vector<int32_t> encode(const std::string &text, bool add_special = true) const;
    std::string decode(const std::vector<int32_t> &ids) const;

    // Exposed for tests.
    std::vector<std::string> pre_tokenize(const std::string &text) const;
    std::vector<int32_t> bpe(const std::string &piece) const;
};

}  // namespace tok
