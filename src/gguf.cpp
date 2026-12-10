#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace gguf {

namespace {

// ggml block geometry. Everything here mirrors ggml's type traits.
struct BlockTraits {
    uint32_t elems;
    uint64_t bytes;
};

BlockTraits block_traits(DType t) {
    switch (t) {
        case DType::F32:   return {1, 4};
        case DType::F16:   return {1, 2};
        case DType::BF16:  return {1, 2};
        case DType::Q4_0:  return {32, 18};
        case DType::Q4_1:  return {32, 20};
        case DType::Q5_0:  return {32, 22};
        case DType::Q5_1:  return {32, 24};
        case DType::Q8_0:  return {32, 34};
        case DType::Q8_1:  return {32, 36};
        case DType::Q2_K:  return {256, 84};
        case DType::Q3_K:  return {256, 110};
        case DType::Q4_K:  return {256, 144};
        case DType::Q5_K:  return {256, 176};
        case DType::Q6_K:  return {256, 210};
        case DType::Q8_K:  return {256, 292};
    }
    return {0, 0};
}

uint16_t rd_u16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd_u64(const uint8_t *p) {
    return static_cast<uint64_t>(rd_u32(p)) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    float v;
    if (exp == 0) {
        // Zero or subnormal: mant * 2^-24.
        v = static_cast<float>(mant) * 5.9604644775390625e-08f;  // 2^-24
    } else if (exp == 31) {
        v = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = (1.0f + static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -v : v;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// ggml reference: dequantize_row_q6_K
void dequant_q6_k(const uint8_t *blk, float *y) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
    const float d = fp16_to_f32(rd_u16(blk + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int8_t>((ql[l + 0] & 0x0F) | ((qh[l] & 0x03) << 4)) - 32;
            const int q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) - 32;
            const int q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) - 32;
            const int q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

std::string type_name(DType t) {
    switch (t) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::Q4_0: return "Q4_0";
        case DType::Q4_1: return "Q4_1";
        case DType::Q5_0: return "Q5_0";
        case DType::Q5_1: return "Q5_1";
        case DType::Q8_0: return "Q8_0";
        case DType::Q8_1: return "Q8_1";
        case DType::Q2_K: return "Q2_K";
        case DType::Q3_K: return "Q3_K";
        case DType::Q4_K: return "Q4_K";
        case DType::Q5_K: return "Q5_K";
        case DType::Q6_K: return "Q6_K";
        case DType::Q8_K: return "Q8_K";
        case DType::BF16: return "BF16";
    }
    return "type_" + std::to_string(static_cast<uint32_t>(t));
}

}  // namespace

// ---------------------------------------------------------------- Value

int64_t Value::as_i64(int64_t def) const {
    switch (type) {
        case Type::U8:
        case Type::U16:
        case Type::U32:
        case Type::U64:
        case Type::Bool:
            return static_cast<int64_t>(u);
        case Type::I8:
        case Type::I16:
        case Type::I32:
        case Type::I64:
            return i;
        case Type::F32:
        case Type::F64:
            return static_cast<int64_t>(f);
        default:
            return def;
    }
}

double Value::as_f64(double def) const {
    switch (type) {
        case Type::U8:
        case Type::U16:
        case Type::U32:
        case Type::U64:
        case Type::Bool:
            return static_cast<double>(u);
        case Type::I8:
        case Type::I16:
        case Type::I32:
        case Type::I64:
            return static_cast<double>(i);
        case Type::F32:
        case Type::F64:
            return f;
        default:
            return def;
    }
}

std::string Value::as_str(const std::string &def) const {
    return type == Type::Str ? s : def;
}

const Value *Value::at(size_t k) const {
    if (type != Type::Arr || k >= arr.size()) return nullptr;
    return &arr[k];
}

// ---------------------------------------------------------------- TensorInfo

uint64_t TensorInfo::n_elements() const {
    if (ne.empty()) return 0;
    uint64_t n = 1;
    for (uint64_t d : ne) n *= d;
    return n;
}

uint64_t type_size(DType t) { return block_traits(t).bytes; }

// ---------------------------------------------------------------- File

File::~File() {
    if (base_ && size_) munmap(const_cast<uint8_t *>(base_), size_);
    if (fd_ >= 0) close(fd_);
}

const Value *File::meta(const std::string &key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

int64_t File::meta_i64(const std::string &key, int64_t def) const {
    const Value *v = meta(key);
    return v ? v->as_i64(def) : def;
}

double File::meta_f64(const std::string &key, double def) const {
    const Value *v = meta(key);
    return v ? v->as_f64(def) : def;
}

std::string File::meta_str(const std::string &key, const std::string &def) const {
    const Value *v = meta(key);
    return v ? v->as_str(def) : def;
}

std::vector<std::string> File::meta_strs(const std::string &key) const {
    std::vector<std::string> out;
    const Value *v = meta(key);
    if (!v || v->type != Type::Arr) return out;
    out.reserve(v->arr.size());
    for (const Value &e : v->arr) {
        if (e.type != Type::Str) return {};
        out.push_back(e.s);
    }
    return out;
}

const TensorInfo *File::tensor(const std::string &name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t *File::raw(const TensorInfo &t) const {
    if (!base_) return nullptr;
    const uint64_t off = data_offset_ + t.offset;
    if (off > size_ || t.nbytes > size_ - off) return nullptr;
    return base_ + off;
}

namespace {

// Array elements carry no type tag; their type comes from the array header.
bool read_payload(const uint8_t *&p, const uint8_t *end, Type t, Value &out, std::string *err) {
    auto need = [&](size_t n) { return static_cast<size_t>(end - p) >= n; };
    out.type = t;
    switch (t) {
        case Type::U8:
        case Type::I8:
        case Type::Bool: {
            if (!need(1)) { if (err) *err = "truncated u8"; return false; }
            out.u = p[0];
            out.i = out.type == Type::I8 ? static_cast<int8_t>(p[0]) : static_cast<int64_t>(p[0]);
            p += 1;
            return true;
        }
        case Type::U16:
        case Type::I16: {
            if (!need(2)) { if (err) *err = "truncated u16"; return false; }
            const uint16_t v = rd_u16(p);
            out.u = v;
            out.i = out.type == Type::I16 ? static_cast<int16_t>(v) : static_cast<int64_t>(v);
            p += 2;
            return true;
        }
        case Type::U32:
        case Type::I32: {
            if (!need(4)) { if (err) *err = "truncated u32"; return false; }
            const uint32_t v = rd_u32(p);
            out.u = v;
            out.i = out.type == Type::I32 ? static_cast<int32_t>(v) : static_cast<int64_t>(v);
            p += 4;
            return true;
        }
        case Type::U64:
        case Type::I64: {
            if (!need(8)) { if (err) *err = "truncated u64"; return false; }
            const uint64_t v = rd_u64(p);
            out.u = v;
            out.i = static_cast<int64_t>(v);
            p += 8;
            return true;
        }
        case Type::F32: {
            if (!need(4)) { if (err) *err = "truncated f32"; return false; }
            const uint32_t bits = rd_u32(p);
            float v;
            std::memcpy(&v, &bits, sizeof(v));
            out.f = v;
            out.u = bits;
            out.i = static_cast<int64_t>(v);
            p += 4;
            return true;
        }
        case Type::F64: {
            if (!need(8)) { if (err) *err = "truncated f64"; return false; }
            const uint64_t bits = rd_u64(p);
            double v;
            std::memcpy(&v, &bits, sizeof(v));
            out.f = v;
            out.i = static_cast<int64_t>(v);
            p += 8;
            return true;
        }
        case Type::Str: {
            if (!need(8)) { if (err) *err = "truncated string length"; return false; }
            const uint64_t len = rd_u64(p);
            p += 8;
            if (len > static_cast<uint64_t>(end - p)) {
                if (err) *err = "string length out of bounds";
                return false;
            }
            out.s.assign(reinterpret_cast<const char *>(p), static_cast<size_t>(len));
            p += len;
            return true;
        }
        case Type::Arr: {
            if (!need(12)) { if (err) *err = "truncated nested array header"; return false; }
            const uint32_t elem_raw = rd_u32(p);
            const uint64_t count = rd_u64(p + 4);
            p += 12;
            if (elem_raw > static_cast<uint32_t>(Type::F64) || elem_raw == static_cast<uint32_t>(Type::Arr)) {
                if (err) *err = "bad array element type " + std::to_string(elem_raw);
                return false;
            }
            if (count > static_cast<uint64_t>(end - p)) {
                if (err) *err = "array count out of bounds";
                return false;
            }
            out.arr.clear();
            out.arr.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                Value &e = out.arr[static_cast<size_t>(i)];
                if (!read_payload(p, end, static_cast<Type>(elem_raw), e, err)) return false;
            }
            return true;
        }
    }
    if (err) *err = "unhandled metadata type";
    return false;
}

}  // namespace

bool File::read_value(const uint8_t *&p, const uint8_t *end, Value &out, std::string *err) {
    if (static_cast<size_t>(end - p) < 4) {
        if (err) *err = "truncated value type";
        return false;
    }
    const uint32_t raw_type = rd_u32(p);
    p += 4;
    if (raw_type > static_cast<uint32_t>(Type::F64)) {
        if (err) *err = "bad metadata value type " + std::to_string(raw_type);
        return false;
    }
    return read_payload(p, end, static_cast<Type>(raw_type), out, err);
}

bool File::open(const std::string &path, std::string *err) {
    auto fail = [&](const std::string &m) {
        if (err) *err = m;
        return false;
    };

    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) return fail("cannot open " + path + ": " + std::strerror(errno));

    struct stat st {};
    if (fstat(fd_, &st) != 0) return fail("fstat failed: " + std::string(std::strerror(errno)));
    if (st.st_size < 32) return fail("file too small to be GGUF");
    size_ = static_cast<size_t>(st.st_size);

    void *m = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) return fail("mmap failed: " + std::string(std::strerror(errno)));
    base_ = static_cast<const uint8_t *>(m);

    const uint8_t *p = base_;
    const uint8_t *end = base_ + size_;

    if (size_ < 4 || std::memcmp(p, "GGUF", 4) != 0) return fail("not a GGUF file");
    p += 4;
    if (end - p < 4) return fail("truncated version");
    const uint32_t version = rd_u32(p);
    p += 4;
    if (version != 2 && version != 3) {
        return fail("unsupported GGUF version " + std::to_string(version));
    }
    if (end - p < 16) return fail("truncated header counts");
    const uint64_t n_tensors = rd_u64(p);
    const uint64_t n_kv = rd_u64(p + 8);
    p += 16;
    if (n_kv > 1000000ull || n_tensors > 1000000ull) return fail("implausible header counts");

    for (uint64_t i = 0; i < n_kv; ++i) {
        if (end - p < 8) return fail("truncated metadata key");
        const uint64_t klen = rd_u64(p);
        p += 8;
        if (klen > static_cast<uint64_t>(end - p)) return fail("metadata key out of bounds");
        const std::string key(reinterpret_cast<const char *>(p), static_cast<size_t>(klen));
        p += klen;
        Value v;
        if (!read_value(p, end, v, err)) return false;
        meta_[key] = std::move(v);
    }

    uint64_t alignment = 32;
    if (const Value *av = meta("general.alignment")) {
        const int64_t a = av->as_i64(32);
        if (a > 0 && a <= 4096) alignment = static_cast<uint64_t>(a);
    }

    tensors_.clear();
    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        if (end - p < 8) return fail("truncated tensor name");
        const uint64_t nlen = rd_u64(p);
        p += 8;
        if (nlen > static_cast<uint64_t>(end - p)) return fail("tensor name out of bounds");
        TensorInfo t;
        t.name.assign(reinterpret_cast<const char *>(p), static_cast<size_t>(nlen));
        p += nlen;

        if (end - p < 4) return fail("truncated tensor rank");
        const uint32_t nd = rd_u32(p);
        p += 4;
        if (nd == 0 || nd > 4) return fail("bad tensor rank for " + t.name);
        if (static_cast<uint64_t>(end - p) < 8ull * nd + 12ull) {
            return fail("truncated tensor info for " + t.name);
        }
        t.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            t.ne[d] = rd_u64(p);
            p += 8;
        }
        t.type = static_cast<DType>(rd_u32(p));
        p += 4;
        t.offset = rd_u64(p);
        p += 8;

        const BlockTraits bt = block_traits(t.type);
        if (bt.elems == 0) return fail("unsupported tensor type for " + t.name);
        const uint64_t n = t.n_elements();
        if (n == 0) return fail("zero-element tensor " + t.name);
        if (n % bt.elems != 0) return fail("tensor element count not a multiple of its block size: " + t.name);
        t.nbytes = (n / bt.elems) * bt.bytes;

        if (t.offset > size_) return fail("tensor offset out of bounds for " + t.name);
        tensors_.push_back(std::move(t));
    }

    const uint64_t consumed = static_cast<uint64_t>(p - base_);
    const uint64_t pad = (alignment - (consumed % alignment)) % alignment;
    if (consumed + pad > size_) return fail("data section starts past end of file");
    data_offset_ = consumed + pad;

    index_.clear();
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const TensorInfo &t = tensors_[i];
        if (data_offset_ + t.offset > size_ || t.nbytes > size_ - (data_offset_ + t.offset)) {
            return fail("tensor data out of bounds for " + t.name);
        }
        index_[t.name] = i;
    }
    return true;
}

bool File::to_f32(const TensorInfo &t, std::vector<float> &out, std::string *err) const {
    auto fail = [&](const std::string &m) {
        if (err) *err = t.name + ": " + m;
        return false;
    };
    const uint8_t *src = raw(t);
    if (!src) return fail("tensor data out of bounds");

    const uint64_t n = t.n_elements();
    out.resize(static_cast<size_t>(n));

    switch (t.type) {
        case DType::F32: {
            for (uint64_t i = 0; i < n; ++i) {
                const uint32_t bits = rd_u32(src + 4 * i);
                std::memcpy(&out[static_cast<size_t>(i)], &bits, sizeof(float));
            }
            return true;
        }
        case DType::F16: {
            for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = fp16_to_f32(rd_u16(src + 2 * i));
            return true;
        }
        case DType::BF16: {
            for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(rd_u16(src + 2 * i));
            return true;
        }
        case DType::Q8_0: {
            const uint64_t blocks = n / 32;
            for (uint64_t b = 0; b < blocks; ++b) {
                const uint8_t *blk = src + b * 34;
                const float d = fp16_to_f32(rd_u16(blk));
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = static_cast<int8_t>(blk[2 + j]);
                    out[static_cast<size_t>(b * 32 + static_cast<uint64_t>(j))] = d * static_cast<float>(q);
                }
            }
            return true;
        }
        case DType::Q4_0: {
            const uint64_t blocks = n / 32;
            for (uint64_t b = 0; b < blocks; ++b) {
                const uint8_t *blk = src + b * 18;
                const float d = fp16_to_f32(rd_u16(blk));
                const uint8_t *qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>(qs[j] & 0x0F) - 8;
                    const int hi = static_cast<int>(qs[j] >> 4) - 8;
                    out[static_cast<size_t>(b * 32 + static_cast<uint64_t>(j))] = d * static_cast<float>(lo);
                    out[static_cast<size_t>(b * 32 + 16 + static_cast<uint64_t>(j))] = d * static_cast<float>(hi);
                }
            }
            return true;
        }
        case DType::Q6_K: {
            const uint64_t blocks = n / 256;
            for (uint64_t b = 0; b < blocks; ++b) {
                dequant_q6_k(src + b * 210, &out[static_cast<size_t>(b * 256)]);
            }
            return true;
        }
        default:
            return fail("dequantization not implemented for " + type_name(t.type));
    }
}

}  // namespace gguf
