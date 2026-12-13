// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <new>
#include <thread>
#include <vector>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

namespace {
PleGeometry g_ple_geometry;
}  // namespace

const PleGeometry& ple_geometry() { return g_ple_geometry; }

void ple_set_geometry(const PleGeometry& g) {
    if (g.n_embd <= 0 || g.n_embd > NG_N_EMBD || g.head_dim <= 0 || g.head_dim > PLE_HEAD_DIM ||
        g.head_dim * PLE_N_HEADS != g.n_embd || g.head_dim % 32 != 0 || g.hc != NG_HC)
        throw std::invalid_argument("ple_set_geometry: n_embd " + std::to_string(g.n_embd) + ", head " +
                                    std::to_string(g.head_dim) + ", hc " + std::to_string(g.hc) +
                                    " is not a PLE these kernels run (16 heads x a multiple of 32, at most " +
                                    std::to_string(NG_N_EMBD) + " wide, hc " + std::to_string(NG_HC) + ")");
    g_ple_geometry = g;
}

bool ple_from_gguf(const std::string& gguf_path, int n_embd, int hc, PleGeometry& g, PleConsts& c, bool& found,
                   std::string& err) {
    found = false;
    c = ple_artifact_consts();
    g = PleGeometry{};
    g.n_embd = n_embd;
    g.hc = hc;
    g.head_dim = n_embd / PLE_N_HEADS;
    try {
        GgufFile f(gguf_path);
        const std::string A = "qwen4exp.";
        auto num = [&](const char* key, uint64_t& out) -> bool {
            const MetaValue* v = f.get(A + key);
            if (v == nullptr || !v->is_num()) return false;
            out = (v->type == MetaType::F32 || v->type == MetaType::F64) ? (uint64_t) v->f : v->u;
            return true;
        };
        auto arr = [&](const char* key, std::vector<uint64_t>& out) -> bool {
            MetaValue v;
            if (!f.get_full(A + key, v) || v.type != MetaType::ARRAY) return false;
            out.clear();
            for (const MetaValue& it : v.items) out.push_back(it.u);
            return true;
        };
        std::vector<uint64_t> mult, vocab, offset, layers;
        const bool has_mult = arr("ple.layer_multipliers", mult);
        const bool has_vocab = arr("ple.head_vocab_sizes", vocab);
        const bool has_offset = arr("ple.head_offsets", offset);
        if (!has_mult && !has_vocab && !has_offset) {
            if (const MetaValue* d = f.get(A + "embedding_length_per_layer_input"); d != nullptr && d->is_num())
                g.head_dim = (int) d->u;
            return true;   // no PLE keys: the canonical constants stay
        }
        if (!has_mult || !has_vocab || !has_offset) {
            err = gguf_path + ": the PLE hash keys are incomplete (layer_multipliers, head_vocab_sizes, head_offsets)";
            return false;
        }
        uint64_t ngram = 0, per = 0, kern = 0, eos = 0, img = 0, head = 0;
        if (!num("ple.ngram_size", ngram) || !num("ple.heads_per_ngram", per) || !num("ple.conv_kernel", kern) ||
            !num("ple.eos_token_id", eos)) {
            err = gguf_path + ": the PLE keys ngram_size, heads_per_ngram, conv_kernel or eos_token_id are missing";
            return false;
        }
        if (ngram != (uint64_t) NGRAM_SIZE || per != (uint64_t) HEADS_PER_NGRAM || kern != (uint64_t) PLE_CONV_KERNEL) {
            err = gguf_path + ": a PLE of n-gram " + std::to_string(ngram) + ", " + std::to_string(per) +
                  " heads per n-gram and conv " + std::to_string(kern) + ": this engine is built for 3, 8 and 4";
            return false;
        }
        if (arr("ple.layers", layers) && !(layers.size() == 1 && layers[0] == 1)) {
            err = gguf_path + ": the PLE is not at layer 1 alone, where this engine runs it";
            return false;
        }
        if (mult.size() != (size_t) NGRAM_SIZE || vocab.size() != (size_t) PLE_N_HEADS ||
            offset.size() != (size_t) PLE_N_HEADS) {
            err = gguf_path + ": the PLE hash arrays have the wrong lengths";
            return false;
        }
        if (num("embedding_length_per_layer_input", head)) g.head_dim = (int) head;
        if (num("ple.image_token_id", img)) g.image_token = (int32_t) img;
        for (int i = 0; i < NGRAM_SIZE; ++i) c.mult[i] = mult[i];
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (vocab[h] == 0 || offset[h] + vocab[h] > (uint64_t) UINT32_MAX) {
                err = gguf_path + ": PLE head " + std::to_string(h) + " does not fit a 32-bit row index";
                return false;
            }
            c.vocab[h] = vocab[h];
            c.offset[h] = offset[h];
        }
        c.eos = (int32_t) eos;
        found = true;
    } catch (const std::exception& e) {
        err = gguf_path + ": " + e.what();
        return false;
    }
    if (g.head_dim * PLE_N_HEADS != g.n_embd) {
        err = gguf_path + ": PLE head " + std::to_string(g.head_dim) + " x " + std::to_string(PLE_N_HEADS) +
              " heads is not n_embd " + std::to_string(g.n_embd);
        return false;
    }
    return true;
}

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

namespace {
void iq4nl_dequant(const uint8_t* row, int head_dim, float* out160) {
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}
}  // namespace

void iq4nl_dequant_row(const uint8_t* row, float* out160) { iq4nl_dequant(row, PLE_HEAD_DIM, out160); }

// ggml type ids (ggml.h): the table types a qwen4exp GGUF ships its n-gram table in
namespace {
constexpr uint32_t T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_IQ4_NL = 20,
                   T_BF16 = 30;
}

uint32_t ple_row_bytes(uint32_t t, int head_dim) {
    if (head_dim <= 0 || head_dim % 32 != 0) return 0;
    const uint32_t blocks = (uint32_t) head_dim / 32;
    switch (t) {
        case T_IQ4_NL: return blocks * 18;
        case T_Q4_0: return blocks * 18;
        case T_Q4_1: return blocks * 20;
        case T_Q5_0: return blocks * 22;
        case T_Q5_1: return blocks * 24;
        case T_Q8_0: return blocks * 34;
        case T_F16: case T_BF16: return (uint32_t) head_dim * 2;
        case T_F32: return (uint32_t) head_dim * 4;
        default: return 0;
    }
}

void ple_dequant_row(uint32_t t, const uint8_t* row, int head_dim, float scale, float* out) {
    switch (t) {
        case T_IQ4_NL:
            iq4nl_dequant(row, head_dim, out);
            break;
        case T_Q4_0:
        case T_Q4_1:
            // dequantize_row_q4_0 / q4_1 (ggml-quants.c): qs[j] holds element j (low nibble) and j+16 (high); Q4_0
            // centres the nibble on 8, Q4_1 adds its block minimum m (llama.cpp's own quants of Qwen4's table at Q3 and
            // below: synthetic0x's Heretic IQ1_M ... Q3_K_L store it in Q4_0)
            for (int b = 0; b < head_dim / 32; ++b) {
                const uint8_t* blk = row + (size_t) b * (t == T_Q4_0 ? 18 : 20);
                uint16_t dbits, mbits = 0;
                std::memcpy(&dbits, blk, 2);
                if (t == T_Q4_1) std::memcpy(&mbits, blk + 2, 2);
                const float d = f32_from_f16(dbits), m = t == T_Q4_1 ? f32_from_f16(mbits) : 0.0f;
                const uint8_t* qs = blk + (t == T_Q4_0 ? 2 : 4);
                for (int j = 0; j < 16; ++j) {
                    if (t == T_Q4_0) {
                        out[b * 32 + j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
                        out[b * 32 + j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
                    } else {
                        out[b * 32 + j] = (float) (qs[j] & 0x0F) * d + m;
                        out[b * 32 + j + 16] = (float) (qs[j] >> 4) * d + m;
                    }
                }
            }
            break;
        case T_Q5_0:
        case T_Q5_1:
            // dequantize_row_q5_0 / q5_1 (ggml-quants.c): the fifth bit of element j is qh bit j, of j+16 bit j+16
            for (int b = 0; b < head_dim / 32; ++b) {
                const uint8_t* blk = row + (size_t) b * (t == T_Q5_0 ? 22 : 24);
                uint16_t dbits, mbits = 0;
                std::memcpy(&dbits, blk, 2);
                if (t == T_Q5_1) std::memcpy(&mbits, blk + 2, 2);
                const float d = f32_from_f16(dbits), m = t == T_Q5_1 ? f32_from_f16(mbits) : 0.0f;
                const uint8_t* p = blk + (t == T_Q5_0 ? 2 : 4);
                uint32_t qh;
                std::memcpy(&qh, p, 4);
                const uint8_t* qs = p + 4;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh0 = (uint8_t) (((qh >> (j + 0)) << 4) & 0x10);
                    const uint8_t xh1 = (uint8_t) (((qh >> (j + 12))) & 0x10);
                    if (t == T_Q5_0) {
                        out[b * 32 + j] = (float) (((qs[j] & 0x0F) | xh0) - 16) * d;
                        out[b * 32 + j + 16] = (float) (((qs[j] >> 4) | xh1) - 16) * d;
                    } else {
                        out[b * 32 + j] = (float) ((qs[j] & 0x0F) | xh0) * d + m;
                        out[b * 32 + j + 16] = (float) ((qs[j] >> 4) | xh1) * d + m;
                    }
                }
            }
            break;
        case T_Q8_0:
            for (int b = 0; b < head_dim / 32; ++b) {
                const uint8_t* blk = row + (size_t) b * 34;
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = f32_from_f16(dbits);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = (float) (int8_t) blk[2 + j] * d;
            }
            break;
        case T_F16:
            for (int j = 0; j < head_dim; ++j) {
                uint16_t h;
                std::memcpy(&h, row + 2 * j, 2);
                out[j] = f32_from_f16(h);
            }
            break;
        case T_BF16:
            for (int j = 0; j < head_dim; ++j) {
                uint16_t h;
                std::memcpy(&h, row + 2 * j, 2);
                const uint32_t u = (uint32_t) h << 16;
                std::memcpy(&out[j], &u, 4);
            }
            break;
        case T_F32:
            std::memcpy(out, row, (size_t) head_dim * 4);
            break;
        default:
            std::memset(out, 0, (size_t) head_dim * sizeof(float));
            return;
    }
    // llama.cpp (#32476): an FP8-sourced table keeps its checkpoint bytes and carries a per-tensor scale, applied
    // after the gather (`ggml_scale(emb, per_layer_tok_embd_scale)`).  Exactly 1 leaves the values untouched.
    if (scale != 1.0f)
        for (int j = 0; j < head_dim; ++j) out[j] *= scale;
}

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    uint32_t rows[PLE_N_HEADS] = {};
    // the table's own format (the Qwen4 port: IQ4_NL 160-wide on Qwen3.8; 128-wide and any of the types
    // `ple_row_bytes` knows on Qwen4's files)
    int head_dim = PLE_HEAD_DIM;
    uint32_t type = 20;                  // IQ4_NL
    uint32_t row_bytes = PLE_ROW_BYTES;
    float scale = 1.0f;
    uint8_t raw[PLE_N_HEADS * PLE_HEAD_DIM * 4] = {};   // the widest row (F32, 160) times 16
    // where the table is in its file, for `load_ram`; and the table read into RAM, once it is (`data` points here)
    std::string path;
    uint64_t table_offset = 0;
    std::unique_ptr<uint8_t[]> ram;
    // `load_ram`'s reader thread fills `ram_next`; the gathering thread takes it over between tokens (`adopt_ram`)
    std::unique_ptr<uint8_t[]> ram_next;
    std::thread loader;
    std::atomic<bool> ram_stop{false};
    std::atomic<int> ram_state{0};   // 0 not asked, 1 reading, 2 read, 3 failed
    // `issue_batch`/`collect_batch`: a window's rows in flight (`pending` with `batch`), their raw bytes and indices
    bool batch = false;
    size_t batch_n = 0;
    std::vector<uint8_t> batch_raw;
    std::vector<uint32_t> batch_rows;
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
    // (Qwen4 35B-A3B: [128, rows].  The width is the table's own; the loader checks it against the model's.)
    if (t->shape.size() != 2 || t->shape[0] == 0 || t->shape[0] > (uint64_t) PLE_HEAD_DIM || t->shape[0] % 32 != 0) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    impl_->head_dim = (int) t->shape[0];
    impl_->type = t->type;
    impl_->row_bytes = ple_row_bytes(t->type, impl_->head_dim);
    if (impl_->row_bytes == 0) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() +
              ": the reader decodes IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, BF16 and F32";
        close();
        return false;
    }
    // the optional per-tensor scale of an FP8-sourced table (llama.cpp #32476), applied after the gather
    impl_->scale = 1.0f;
    if (const TensorInfo* sc = impl_->file->find("per_layer_token_embd.scale")) {
        if (sc->type != 0 || sc->elements() != 1) {
            err = "per_layer_token_embd.scale must be one F32";
            close();
            return false;
        }
        std::memcpy(&impl_->scale, impl_->file->tensor_data(*sc), 4);
    }
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->row_bytes;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1 ||
                       (impl_->file->tensors().size() == 2 && impl_->file->find("per_layer_token_embd.scale"));
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->row_bytes, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    impl_->path = gguf_path;
    impl_->table_offset = impl_->file->data_start() + t->offset;
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->row_bytes)) {
            close();
            return false;
        }
        impl_->n_rows = n_rows;
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::close() {
    if (impl_->loader.joinable()) {
        impl_->ram_stop.store(true);
        impl_->loader.join();
    }
    impl_->ram_state.store(0);
    impl_->ram_next.reset();
    impl_->ram.reset();
    impl_->reader.close();
    impl_->pending = false;
    impl_->batch = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
}

bool PleTable::load_ram(std::string& err) {
    if (impl_->loader.joinable() || impl_->ram) return true;
    if (impl_->n_rows == 0 || impl_->path.empty()) { err = "the n-gram table is not open"; return false; }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->row_bytes;
    std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) need]);
    if (!buf) { err = "no " + std::to_string(need >> 20) + " MiB of RAM for the n-gram table"; return false; }
    impl_->ram_next = std::move(buf);
    impl_->ram_stop.store(false);
    impl_->ram_state.store(1);
    Impl* im = impl_;
    impl_->loader = std::thread([im, need] {
        const auto t0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
        // the path is UTF-8 (as DirectFile reads it); "S": a sequential read, the cache lets its pages go sooner
        std::wstring wpath((size_t) std::max(MultiByteToWideChar(CP_UTF8, 0, im->path.c_str(), -1, nullptr, 0), 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, im->path.c_str(), -1, wpath.data(), (int) wpath.size());
        std::FILE* f = _wfopen(wpath.c_str(), L"rbS");
#else
        std::FILE* f = std::fopen(im->path.c_str(), "rb");
#endif
        bool ok = f != nullptr;
#if defined(_WIN32)
        ok = ok && _fseeki64(f, (long long) im->table_offset, SEEK_SET) == 0;
#else
        ok = ok && fseeko(f, (off_t) im->table_offset, SEEK_SET) == 0;
        if (ok) (void) posix_fadvise(fileno(f), (off_t) im->table_offset, (off_t) need, POSIX_FADV_SEQUENTIAL);
#endif
        uint64_t got = 0;
        constexpr uint64_t kChunk = 64ull << 20;   // sequential reads of 64 MiB: the drive's full speed
        while (ok && got < need && !im->ram_stop.load(std::memory_order_relaxed)) {
            const size_t n = std::fread(im->ram_next.get() + got, 1, (size_t) std::min<uint64_t>(kChunk, need - got), f);
            if (n == 0) break;
#if !defined(_WIN32)
            // the copy is ours now: the file's pages leave the cache instead of holding the table twice
            (void) posix_fadvise(fileno(f), (off_t) (im->table_offset + got), (off_t) n, POSIX_FADV_DONTNEED);
#endif
            got += n;
        }
        if (f != nullptr) std::fclose(f);
        if (im->ram_stop.load()) return;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (got != need) {
            std::fprintf(stderr, "mantissa: the n-gram table stays on the drive: read %llu of %llu bytes of %s\n",
                         (unsigned long long) got, (unsigned long long) need, im->path.c_str());
            im->ram_state.store(3, std::memory_order_release);
            return;
        }
        std::fprintf(stderr, "mantissa: the n-gram table is in RAM: %.2f GiB read in %.1f s (%.2f GiB/s)\n",
                     (double) need / (1024.0 * 1024 * 1024), s, s > 0 ? (double) need / (1024.0 * 1024 * 1024) / s : 0.0);
        im->ram_state.store(2, std::memory_order_release);
    });
    return true;
}

void PleTable::adopt_ram() const {
    // between tokens only (no row read pending), on the thread that gathers: from here every row is a copy out of RAM
    if (impl_->pending || impl_->ram || impl_->ram_state.load(std::memory_order_acquire) != 2) return;
    impl_->loader.join();
    impl_->reader.close();
    delete impl_->file;
    impl_->file = nullptr;
    impl_->ram = std::move(impl_->ram_next);
    impl_->data = impl_->ram.get();
    impl_->mode = PleIo::Mmap;
}

uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->row_bytes; }
bool PleTable::in_ram() const { return (bool) impl_->ram; }
int PleTable::ram_state() const { return impl_->ram ? 2 : impl_->ram_state.load(std::memory_order_acquire); }

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }
int PleTable::head_dim() const { return impl_->head_dim; }
uint32_t PleTable::type() const { return impl_->type; }
float PleTable::scale() const { return impl_->scale; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_HEAD_DIM * 4];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) impl_->head_dim * sizeof(float));
            return;
        }
        ple_dequant_row(impl_->type, raw, impl_->head_dim, impl_->scale, out160);
        impl_->bytes_read += impl_->row_bytes;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) impl_->head_dim * sizeof(float));
        return;
    }
    ple_dequant_row(impl_->type, impl_->data + (size_t) row * impl_->row_bytes, impl_->head_dim, impl_->scale, out160);
    impl_->bytes_read += impl_->row_bytes;
}

bool PleTable::issue(const uint32_t* rows16) {
    adopt_ram();
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->row_bytes);
            ranges[n].NumberOfBytes = impl_->row_bytes;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    if (!impl_->pending || impl_->batch) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            ple_dequant_row(impl_->type, impl_->raw + (size_t) h * impl_->row_bytes, impl_->head_dim, impl_->scale,
                            out2560 + (size_t) h * impl_->head_dim);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->row_bytes;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * impl_->head_dim);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    adopt_ram();
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        std::vector<uint8_t> raw(n * impl_->row_bytes);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            ple_dequant_row(impl_->type, raw.data() + i * impl_->row_bytes, impl_->head_dim, impl_->scale,
                            out + i * impl_->head_dim);
        impl_->bytes_read += (uint64_t) n * impl_->row_bytes;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(rows[i], out + i * impl_->head_dim);
    return true;
}

bool PleTable::issue_batch(const uint32_t* rows, size_t n_tokens, std::string& err) {
    if (impl_->pending) { err = "PleTable::issue_batch while rows are in flight"; return false; }
    adopt_ram();
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    impl_->batch_n = n;
    if (impl_->mode == PleIo::Direct) {
        impl_->batch_raw.resize(n * impl_->row_bytes);
        impl_->ticket = impl_->reader.issue(rows, n, impl_->batch_raw.data());
    } else {
        impl_->batch_rows.assign(rows, rows + n);
    }
    impl_->pending = true;
    impl_->batch = true;
    return true;
}

bool PleTable::collect_batch(float* out, std::string& err) {
    if (!impl_->pending || !impl_->batch) { err = "PleTable::collect_batch without issue_batch"; return false; }
    impl_->pending = false;
    impl_->batch = false;
    const size_t n = impl_->batch_n;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            ple_dequant_row(impl_->type, impl_->batch_raw.data() + i * impl_->row_bytes, impl_->head_dim, impl_->scale,
                            out + i * impl_->head_dim);
        impl_->bytes_read += (uint64_t) n * impl_->row_bytes;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(impl_->batch_rows[i], out + i * impl_->head_dim);
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats& s = impl_->reader.stats();
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0) {
        const size_t n = std::strlen(buf);
        std::snprintf(buf + n, sizeof buf - n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    }
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    adopt_ram();
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * impl_->head_dim * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->row_bytes);
            ranges[n].NumberOfBytes = impl_->row_bytes;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * impl_->head_dim);
}

}  // namespace strata::kernels
