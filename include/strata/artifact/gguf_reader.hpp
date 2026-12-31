// include/strata/artifact/gguf_reader.hpp - generated from src/artifact/gguf_reader.cpp by
// scripts/split_artifact.py.  Header-only on purpose: the reader is one translation unit's worth of
// code with no state to hide, and a header-only split cannot introduce a duplicate-symbol or
// missing-declaration bug in code that is already validated.
#pragma once
// src/artifact/gguf_reader.cpp - P1.S2: GGUF v3 reader, mmap, no ggml dependency.
//
// The C++ counterpart of tools/gguf_reader.py, which has been the reference since P0.S6 (written
// because gguf-py cannot represent type 42 / Q2_0). Per P1.S2 it must:
//   * mmap the file and parse header, metadata KV (ALL value types incl. arrays), tensor directory
//   * be multi-shard aware (split.* keys)
//   * carry an architecture guard: general.architecture == "qwen4exp" and the compiled-in constants
//     must match, refusing with a precise error otherwise
//   * have no ggml dependency
//
// This file is the reader plus a `--check` mode that validates it the way the Python one is
// validated: parse the tiny model AND both real shards, and report counts that other harnesses have
// already established independently (1,223 / 1 tensors; 202 Q2_0 in shard 1). Agreement with those
// numbers is the test.
//
// Build: scripts/build_artifact.bat        Run: gguf_reader.exe <file.gguf> [--check]

#include "strata/kernels/tq_types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>
#include <algorithm>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min/max macros break std::min/std::max in every file that includes this one
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata {

// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
    case 0:
        return "F32";
    case 1:
        return "F16";
    case 2:
        return "Q4_0";
    case 3:
        return "Q4_1";
    case 6:
        return "Q5_0";
    case 7:
        return "Q5_1";
    case 8:
        return "Q8_0";
    case 9:
        return "Q8_1";
    case 10:
        return "Q2_K";
    case 11:
        return "Q3_K";
    case 12:
        return "Q4_K";
    case 13:
        return "Q5_K";
    case 14:
        return "Q6_K";
    case 15:
        return "Q8_K";
    case 16:
        return "IQ2_XXS";
    case 17:
        return "IQ2_XS";
    case 18:
        return "IQ3_XXS";
    case 19:
        return "IQ1_S";
    case 20:
        return "IQ4_NL";
    case 21:
        return "IQ3_S";
    case 22:
        return "IQ2_S";
    case 23:
        return "IQ4_XS";
    case 30:
        return "BF16";
    case 34:
        return "TQ1_0";
    case 35:
        return "TQ2_0";
    case 39:
        return "MXFP4";
    case 40:
        return "NVFP4";
    case 41:
        return "Q1_0";
    case 42:
        return "Q2_0";
    case 144:   // Gyro's trellis types (AgentionAI; strata/kernels/tq_types.hpp)
        return "TQ2_T";
    case 145:
        return "TQK6";
    case 146:
        return "TQK7";
    case 147:
        return "TQP5";
    case 148:
        return "TQP6";
    case 149:
        return "TQP7";
    case 150:
        return "TQK5";
    case 151:
        return "TQK4";
    default:
        return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18 - proven from this artifact's
// own offset brackets in P0.S6 and recorded in docs/q2_0-contract.md.
inline bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:
        elems = 1;
        bytes = 4;
        return true;
    case 1:
    case 30:
        elems = 1;
        bytes = 2;
        return true;
    case 2:
        elems = 32;
        bytes = 18;
        return true;
    case 3:
        elems = 32;
        bytes = 20;
        return true;
    case 6:
        elems = 32;
        bytes = 22;
        return true;
    case 7:
        elems = 32;
        bytes = 24;
        return true;
    case 8:
        elems = 32;
        bytes = 34;
        return true;
    case 9:
        elems = 32;
        bytes = 36;
        return true;
    case 10:
        elems = 256;
        bytes = 84;
        return true;
    case 11:
        elems = 256;
        bytes = 110;
        return true;
    case 12:
        elems = 256;
        bytes = 144;
        return true;
    case 13:
        elems = 256;
        bytes = 176;
        return true;
    case 14:
        elems = 256;
        bytes = 210;
        return true;
    case 16:
        elems = 256;
        bytes = 66;
        return true;
    case 17:
        elems = 256;
        bytes = 74;
        return true;
    case 18:
        elems = 256;
        bytes = 98;
        return true;
    case 20:
        elems = 32;
        bytes = 18;
        return true;
    case 21:   // IQ3_S
        elems = 256;
        bytes = 110;
        return true;
    case 22:   // IQ2_S
        elems = 256;
        bytes = 82;
        return true;
    case 23:
        elems = 256;
        bytes = 136;
        return true;
    case 29:   // IQ1_M
        elems = 256;
        bytes = 56;
        return true;
    case 19:   // IQ1_S (unsloth's UD-IQ1_S experts): d, qs[32], qh[8]
        elems = 256;
        bytes = 50;
        return true;
    case 39:   // MXFP4 (MXFP4_MOE experts): an E8M0 scale and 16 bytes of 4-bit values
        elems = 32;
        bytes = 17;
        return true;
    case 42:
        elems = 64;
        bytes = 18;
        return true;
    case 144:   // Gyro's: an FP16 scale and the trellis' steps
    case 145:
    case 146:
    case 147:
    case 148:
    case 149:
    case 150:
    case 151:
        elems = 128;
        bytes = kernels::tq_block_bytes((int) t);
        return true;
    default:
        return false;
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

/// Bytes of one row of `ne0` elements of ggml type `type`, or 0 for a type this reader does not size.
inline uint64_t ggml_row_bytes(uint32_t type, uint64_t ne0) {
    uint64_t be = 0, bb = 0;   // elements per block, bytes per block
    switch (type) {
    case 0: be = 1; bb = 4; break;      // F32
    case 1: case 30: be = 1; bb = 2; break;   // F16, BF16
    case 2: be = 32; bb = 18; break;    // Q4_0
    case 3: be = 32; bb = 20; break;    // Q4_1
    case 6: be = 32; bb = 22; break;    // Q5_0
    case 7: be = 32; bb = 24; break;    // Q5_1
    case 8: be = 32; bb = 34; break;    // Q8_0
    case 10: be = 256; bb = 84; break;  // Q2_K
    case 11: be = 256; bb = 110; break; // Q3_K
    case 12: be = 256; bb = 144; break; // Q4_K
    case 13: be = 256; bb = 176; break; // Q5_K
    case 14: be = 256; bb = 210; break; // Q6_K
    case 16: be = 256; bb = 66; break;  // IQ2_XXS
    case 17: be = 256; bb = 74; break;  // IQ2_XS
    case 18: be = 256; bb = 98; break;  // IQ3_XXS
    case 19: be = 256; bb = 50; break;  // IQ1_S
    case 20: be = 32; bb = 18; break;   // IQ4_NL
    case 21: be = 256; bb = 110; break; // IQ3_S
    case 22: be = 256; bb = 82; break;  // IQ2_S
    case 23: be = 256; bb = 136; break; // IQ4_XS
    case 29: be = 256; bb = 56; break;  // IQ1_M
    case 39: be = 32; bb = 17; break;   // MXFP4
    case 42: be = 64; bb = 18; break;   // Q2_0
    case 144: case 145: case 146: case 147: case 148: case 149: case 150: case 151:   // Gyro's
        be = 128; bb = kernels::tq_block_bytes((int) type); break;
    default: return 0;
    }
    return ne0 % be ? 0 : ne0 / be * bb;
}

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (pos_ + n > size_) throw std::runtime_error("GGUF: unexpected end of file in header");
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t)n);
        pos_ += (size_t)n;
        return s;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const { return (type == MetaType::F32 || type == MetaType::F64) ? f : (double)u; }
};

// keep: the items of an array kept (the rest are read past) - a sample by default, the count is what matters
inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0, uint64_t keep = 64) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>() ? 1 : 0;
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        v.count = c.read<uint64_t>();
        if (v.count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        v.items.reserve((size_t)std::min<uint64_t>(v.count, keep));
        for (uint64_t i = 0; i < v.count; ++i) {
            MetaValue e = read_value(c, v.elem, depth + 1);
            if (i < keep) v.items.push_back(std::move(e)); // keep a sample; the count is what matters
        }
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

class GgufFile {
public:
    explicit GgufFile(const std::string& path) : path_(path) {
        try { open(); }
        catch (...) { close(); throw; }
    }
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return size_; }
    const std::string& path() const { return path_; }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    // A metadata value with every item of its arrays (metadata() keeps a sample of each): the header walked again to
    // the key - for the few readers that want a whole array (the tokenizer's tokens).  false: no such key.
    bool get_full(const std::string& key, MetaValue& out) const {
        if (meta_.find(key) == meta_.end()) return false;
        Cursor c(base_, (size_t) size_);
        c.read<uint32_t>();   // magic, version, n_tensors (parse() checked them)
        c.read<uint32_t>();
        c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = c.str();
            const MetaType t = (MetaType)c.read<uint32_t>();
            if (k == key) {
                out = read_value(c, t, 0, UINT64_MAX);
                return true;
            }
            read_value(c, t, 0, 0);
        }
        return false;
    }
    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }
    // The file no longer mapped nor open: what was read of its header stays, tensor_data() and get_full() are over
    void unmap() { close(); }

private:
    void open() {
#ifdef _WIN32
        HANDLE h = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path_);
        LARGE_INTEGER li{};
        GetFileSizeEx(h, &li);
        size_ = (uint64_t)li.QuadPart;
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("CreateFileMapping failed");
        }
        base_ = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base_) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("MapViewOfFile failed");
        }
        map_ = m;
        file_ = h;
#else
        int fd = ::open(path_.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path_);
        fd_ = fd;
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed");
        size_ = (uint64_t)st.st_size;
        void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
        base_ = (const uint8_t*)p;
#endif
        parse();
    }
    void close() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (map_) CloseHandle((HANDLE)map_);
        if (file_) CloseHandle((HANDLE)file_);
        map_ = file_ = nullptr;
#else
        if (base_) munmap((void*)base_, size_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        base_ = nullptr;
    }

    void parse() {
        Cursor c(base_, size_);
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        version_ = c.read<uint32_t>();
        if (version_ != 3)
            throw std::runtime_error("GGUF v" + std::to_string(version_) + ", this reader handles v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            MetaType t = (MetaType)c.read<uint32_t>();
            meta_.emplace(std::move(key), read_value(c, t));
        }
        tensors_.reserve((size_t)n_tensors);
        // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
        // duplicate would silently win by position.  Refuse the file at open instead, naming both.
        std::set<std::string> names;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.str();
            if (!names.insert(t.name).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            const uint32_t nd = c.read<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
            // some writers keep all four dimensions, [2688, 131072, 1, 1] (NVIDIA's own GGUFs): the trailing ones say
            // nothing and llama.cpp drops them (ggml_n_dims), so a matrix is 2-D here whoever wrote the file
            while (t.shape.size() > 1 && t.shape.back() == 1) t.shape.pop_back();
            t.type = c.read<uint32_t>();
            t.offset = c.read<uint64_t>();
            tensors_.push_back(std::move(t));
        }
        uint64_t align = 32;
        if (const MetaValue* a = get("general.alignment"))
            if (a->u) align = a->u;
        alignment_ = align;
        data_start_ = (c.pos() + align - 1) / align * align;
        // a metadata-only shard (unsloth's shard 1: the whole tokenizer, zero tensors) can end
        // inside the alignment padding - there is no data section to validate
        if (data_start_ > size_ && !tensors_.empty())
            throw std::runtime_error("GGUF: data section starts past EOF");
        split_merged();
    }

    // llama.cpp's converter (since its "merge tensors on convert" change) writes some qwen4exp projections that read
    // the same input as ONE tensor, [a rows | b rows]: attn_qkv_gate = attn_qkv | attn_gate, ssm_beta_alpha =
    // ssm_beta | ssm_alpha, hc_{attn,ffn}_down_inject = hc_*_down | hc_*_inject (Qwen4 35B-A3B's GGUFs).  Rows are
    // contiguous in GGUF, so each part is the same bytes at a row offset: the merged tensor is replaced here by the
    // separate tensors the engine reads (the directory keeps one entry per byte range, as the readers that check
    // for overlapping spans expect).  A file that already has the parts is left as is.
    void split_merged() {
        const MetaValue* arch = get("general.architecture");
        if (arch == nullptr || arch->s != "qwen4exp") return;
        auto meta_u = [&](const char* key) -> uint64_t {
            const MetaValue* v = get(std::string("qwen4exp.") + key);
            return v != nullptr && v->is_num() ? (uint64_t) v->num() : 0;
        };
        struct Rule { const char* merged; const char* a; const char* b; };
        static const Rule rules[] = {
            {".attn_qkv_gate.weight", ".attn_qkv.weight", ".attn_gate.weight"},
            {".ssm_beta_alpha.weight", ".ssm_beta.weight", ".ssm_alpha.weight"},
            {".hc_attn_down_inject.weight", ".hc_attn_down.weight", ".hc_attn_inject.weight"},
            {".hc_ffn_down_inject.weight", ".hc_ffn_down.weight", ".hc_ffn_inject.weight"},
        };
        std::set<std::string> have;
        for (const auto& t : tensors_) have.insert(t.name);
        std::vector<TensorInfo> out;
        out.reserve(tensors_.size() + 64);
        for (const auto& t : tensors_) {
            bool split = false;
            for (const Rule& r : rules) {
                const size_t n = std::strlen(r.merged);
                if (t.name.size() <= n || t.name.compare(t.name.size() - n, n, r.merged) != 0) continue;
                const std::string stem = t.name.substr(0, t.name.size() - n);
                if (have.count(stem + r.a) || have.count(stem + r.b)) continue;
                if (t.shape.size() != 2) throw std::runtime_error("GGUF: merged tensor " + t.name + " is not 2-D");
                const uint64_t rows = t.shape[1];
                uint64_t nb = 0;   // the second part's rows
                if (r.merged[1] == 'a') nb = meta_u("ssm.inner_size");            // attn_gate: the value width
                else if (r.merged[1] == 's') nb = rows / 2;                        // beta | alpha: one per head each
                else nb = meta_u("hyper_connection.count");                        // inject: one per stream
                const uint64_t rb = ggml_row_bytes(t.type, t.shape[0]);
                if (nb == 0 || nb >= rows || rb == 0)
                    throw std::runtime_error("GGUF: cannot split the merged tensor " + t.name);
                TensorInfo a = t, b = t;
                a.name = stem + r.a;
                a.shape[1] = rows - nb;
                b.name = stem + r.b;
                b.shape[1] = nb;
                b.offset = t.offset + (rows - nb) * rb;
                out.push_back(std::move(a));
                out.push_back(std::move(b));
                split = true;
                break;
            }
            if (!split) out.push_back(t);
        }
        tensors_ = std::move(out);
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;
    uint32_t version_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::vector<TensorInfo> tensors_;
    std::map<std::string, MetaValue> meta_;
};

// ---- architecture guard (P1.S2). The engine is specialised to ONE model; anything else must be
// refused with a precise error rather than silently mis-run.
struct Qwen4ExpGuard {
    uint32_t block_count = 0, hidden = 0, experts = 0, experts_used = 0, head_count = 0,
             head_count_kv = 2;   // 0 = presence-only: pruned variants (the Qwen Coder) legitimately ship
                                  // fewer experts than the canonical 512; the graph reads the true value
    // With the three above left at 0, the (layers, width, heads) triple must be one the kernels are built for:
    // Qwen3.8-Flash-Next (48, 2560, 24) or Qwen4 35B-A3B (40, 2048, 16).  qwen4exp_known_sizes() is the list.
    bool known_sizes = true;
};

/// The qwen4exp sizes this engine's kernels are instantiated for: {trunk layers, n_embd, attention heads}.
/// Anything else is refused at load, by name, rather than run through a kernel built for another width.
struct Qwen4ExpSizes { uint32_t layers, embd, heads; const char* name; };
inline const Qwen4ExpSizes* qwen4exp_known_sizes(size_t& n) {
    // (Qwen3.8-Flash-Next: its kernels' instances stayed when its setup left on 4 Dec - the drafter's 2560 x 640
    // moe_grouped_s2 aside, so it runs without --mtp)
    static const Qwen4ExpSizes k[] = {{48, 2560, 24, "Qwen3.8-Flash-Next"}, {40, 2048, 16, "Qwen4 35B-A3B"}};
    n = sizeof k / sizeof k[0];
    return k;
}

inline std::string check_architecture(const GgufFile& g, const Qwen4ExpGuard& want = {}) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    struct Req {
        const char* key;
        uint64_t want;
    };
    const Req reqs[] = {
        {"qwen4exp.block_count", want.block_count},
        {"qwen4exp.embedding_length", want.hidden},
        {"qwen4exp.expert_count", want.experts},
        {"qwen4exp.expert_used_count", want.experts_used},
        {"qwen4exp.attention.head_count", want.head_count},
        {"qwen4exp.attention.head_count_kv", want.head_count_kv},
    };
    // (a GGUF that ships its MTP block counts it into block_count - nextn_predict_layers more; the runner serves the
    //  trunk, the packer leaves the MTP block out)
    const MetaValue* nextn = g.get("qwen4exp.nextn_predict_layers");
    const uint64_t extra = nextn ? nextn->u : 0;
    for (const auto& r : reqs) {
        const MetaValue* v = g.get(r.key);
        if (!v) return std::string("missing ") + r.key;
        if (r.want && v->u != r.want && !(r.key == reqs[0].key && extra > 0 && v->u == r.want + extra))
            return std::string(r.key) + " = " + std::to_string(v->u) + ", expected " + std::to_string(r.want);
    }
    if (want.known_sizes && want.block_count == 0 && want.hidden == 0 && want.head_count == 0) {
        const uint64_t layers = g.get(reqs[0].key)->u - extra, embd = g.get(reqs[1].key)->u,
                       heads = g.get(reqs[4].key)->u;
        size_t n = 0;
        const Qwen4ExpSizes* k = qwen4exp_known_sizes(n);
        bool ok = false;
        std::string known;
        for (size_t i = 0; i < n; ++i) {
            ok = ok || (layers == k[i].layers && embd == k[i].embd && heads == k[i].heads);
            known += std::string(i ? ", " : "") + k[i].name + " (" + std::to_string(k[i].layers) + " layers, " +
                     std::to_string(k[i].embd) + " wide, " + std::to_string(k[i].heads) + " heads)";
        }
        if (!ok)
            return "qwen4exp with " + std::to_string(layers) + " layers, " + std::to_string(embd) + " wide and " +
                   std::to_string(heads) + " attention heads: the kernels are built for " + known;
    }
    return {}; // empty == ok
}

} // namespace strata
