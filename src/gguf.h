#pragma once
// Minimal GGUF v2/v3 reader: metadata, tensor table, mmap, dequant to fp32.
// Only what an embedding model needs. No writer.

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gguf {

enum class Type : uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7,
    Str = 8, Arr = 9, U64 = 10, I64 = 11, F64 = 12,
};

// ggml tensor types. Names match ggml_type.
enum class DType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    BF16 = 30,
};

struct Value {
    Type type = Type::U32;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<Value> arr;

    int64_t as_i64(int64_t def = 0) const;
    double as_f64(double def = 0.0) const;
    std::string as_str(const std::string &def = "") const;
    const Value *at(size_t k) const;
    size_t size() const { return type == Type::Arr ? arr.size() : 0; }
};

struct TensorInfo {
    std::string name;
    DType type = DType::F32;
    std::vector<uint64_t> ne;  // ne[0] is the fastest-varying axis
    uint64_t offset = 0;       // bytes from the data section start
    uint64_t nbytes = 0;

    uint64_t n_elements() const;
    int n_dims() const { return static_cast<int>(ne.size()); }
};

class File {
public:
    File() = default;
    ~File();
    File(const File &) = delete;
    File &operator=(const File &) = delete;

    bool open(const std::string &path, std::string *err);

    const std::map<std::string, Value> &metadata() const { return meta_; }
    const std::vector<TensorInfo> &tensors() const { return tensors_; }

    const Value *meta(const std::string &key) const;
    int64_t meta_i64(const std::string &key, int64_t def = 0) const;
    double meta_f64(const std::string &key, double def = 0.0) const;
    std::string meta_str(const std::string &key, const std::string &def = "") const;
    std::vector<std::string> meta_strs(const std::string &key) const;

    const TensorInfo *tensor(const std::string &name) const;
    const uint8_t *raw(const TensorInfo &t) const;

    // Dequantize or convert to fp32. Supported: F32, F16, BF16, Q8_0, Q4_0, Q6_K.
    bool to_f32(const TensorInfo &t, std::vector<float> &out, std::string *err) const;

    std::string arch() const { return meta_str("general.architecture"); }
    size_t file_size() const { return size_; }

private:
    int fd_ = -1;
    const uint8_t *base_ = nullptr;
    size_t size_ = 0;
    uint64_t data_offset_ = 0;
    std::map<std::string, Value> meta_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> index_;

    bool read_value(const uint8_t *&p, const uint8_t *end, Value &out, std::string *err);
};

// Bytes per element for a dtype (fractional for block types; use block sizes instead).
uint64_t type_size(DType t);

}  // namespace gguf
