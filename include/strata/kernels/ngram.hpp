// include/strata/kernels/ngram.hpp - P2.S4: the PLE n-gram hash and the per-layer token table.
//
// Two halves that share nothing but the row indices they exchange:
//
//   * `ngram_rows` - the HOST hash.  Sixteen row indices per token from the last three token ids, computed
//     with 64-bit multiply/xor and no tensor op at all.  `qwen4exp.cpp` L1092-1124, where the source says
//     outright that it is host-side because "ggml has no int64 and no xor".
//   * `PleTable`  - the row gather.  `per_layer_token_embd.weight` is IQ4_NL and is NOT IN THE PACK: it is
//     51.2e9 elements (28.8 GB) in the ORIGINAL second GGUF shard, and it is the only tensor this engine
//     reads from the GGUF rather than from the canonical pack.
//
// THE HASH IS THE ONE PLACE IN THIS MODEL WHERE A WRONG BIT IS SILENTLY PLAUSIBLE.  Every one of its
// properties has a rival reading that produces a valid index in range:
//
//   * XOR, not sum.  Two equal tokens with equal multipliers cancel to zero under XOR and double under sum.
//   * `%` vocab_size, not `& (vocab_size-1)`.  The vocab sizes are 20000003, 20000023, 20000033, ... - not
//     powers of two, so a mask would be a different function.
//   * the EOS cut propagates FORWARD: an EOS at any position replaces that position AND every older one.
//   * a missing predecessor is `LLAMA_TOKEN_NULL = -1`, tested as `t < 0`.  Token id 0 is a REAL token.
//   * the token's OWN eos does not cut its own context - only the predecessors are examined.
//
// All of those are asserted observable in `ple_parity.cpp` rather than trusted.
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

// ---- geometry, every value confirmed against the artifact (docs/gguf-metadata.txt) ----
//
// **THE WIDTHS BELOW ARE QWEN3.8-FLASH-NEXT'S, AND SINCE THE QWEN4 PORT THEY ARE THE MAXIMUM, NOT THE MODEL.**
// Qwen4 35B-A3B is the same qwen4exp PLE with n_embd 2048 and a 128-wide head (16 x 128 = 2048), so
// `NG_N_EMBD`, `NG_HC_DIM`, `PLE_HEAD_DIM` and `PLE_ROW_BYTES` may size a worst-case buffer but must not drive
// indexing: the model's own values are `ple_geometry()` (set once at load, `ple_set_geometry`).  The counts that
// both models share (n-gram size, heads, conv kernel, history, hc) stay compile-time, and `ple_from_gguf`
// refuses a file whose metadata says otherwise.
inline constexpr int NG_N_EMBD = 2560;          // n_embd (the maximum: Qwen3.8-Flash-Next's)
inline constexpr int PLE_HEAD_DIM = 160;        // qwen4exp.embedding_length_per_layer_input (the maximum)
inline constexpr int NGRAM_SIZE = 3;            // qwen4exp.ple.ngram_size
inline constexpr int HEADS_PER_NGRAM = 8;       // qwen4exp.ple.heads_per_ngram
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   // 16
inline constexpr int PLE_CONV_KERNEL = 4;       // qwen4exp.ple.conv_kernel
inline constexpr int32_t PLE_EOS_TOKEN_ID = 248044;
inline constexpr int NG_HC = 4;                 // hyper_connection.count
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;                      // 10240
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;       // 9
inline constexpr int32_t TOKEN_NULL = -1;       // LLAMA_TOKEN_NULL
inline constexpr float NG_RMS_EPS = 1e-6f;

// The table: [160, 320001536] IQ4_NL.  ne0 = 160 is the FAST axis, so one row is 160 contiguous elements =
// 5 blocks of 32 at 18 bytes = 90 bytes.  The head-slowest flatten then makes 16 rows exactly n_embd = 2560.
inline constexpr uint64_t PLE_TABLE_ROWS = 320001536ull;
inline constexpr int PLE_ROW_BYTES = (PLE_HEAD_DIM / 32) * 18;           // 90

/// The artifact's own hash constants, transcribed from `docs/gguf-dump-shard1.txt`:
///
///     layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
///     head_vocab_sizes  = [20000003, 20000023, ...]          16 entries, NOT an arithmetic sequence
///     head_offsets      = [0, 20000003, 40000026, ...]       the running sum of head_vocab_sizes
///
/// `ref/ngram.py::selftest` calls its own copies "synthetic but STRUCTURALLY REAL"; they are in fact
/// `20000003 + 10*i` for the vocab sizes, which the artifact's are not (20000003, 20000023, 20000033 - the
/// differences are 20, 10, ...).  A selftest is free to use whatever constants it likes, but a PARITY test
/// against the artifact must use these, and the difference is recorded because it is exactly the kind of
/// thing that gets copied from the reference into an engine.
struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
    int32_t eos = PLE_EOS_TOKEN_ID;   ///< `qwen4exp.ple.eos_token_id`: the cut token and the missing-predecessor fill
};
/// Qwen3.8-Flash-Next's constants, as transcribed.  The fallback when a GGUF carries no `qwen4exp.ple.*` keys.
PleConsts ple_artifact_consts();

/// The PLE's per-model geometry (the Qwen4 port).  Defaults are Qwen3.8-Flash-Next's, so a process that never
/// calls `ple_set_geometry` behaves exactly as before.
struct PleGeometry {
    int n_embd = NG_N_EMBD;          ///< the model's width = PLE_N_HEADS * head_dim
    int hc = NG_HC;                  ///< hyper-connection streams
    int head_dim = PLE_HEAD_DIM;     ///< `embedding_length_per_layer_input`: one table row's elements
    int32_t image_token = 0;         ///< `ple.image_token_id` (0: none - an image position hashes as eos)
    int hc_dim() const { return hc * n_embd; }
};
const PleGeometry& ple_geometry();
/// Set once at load, BEFORE any PLE buffer is sized or any graph captured.  Throws std::invalid_argument for a
/// geometry the kernels cannot run (n_embd above NG_N_EMBD, head_dim * PLE_N_HEADS != n_embd, hc != NG_HC).
void ple_set_geometry(const PleGeometry& g);

/// Reads `qwen4exp.ple.*` from a GGUF's metadata: the hash constants (layer_multipliers, head_vocab_sizes,
/// head_offsets, eos_token_id), the image token and the head width (`embedding_length_per_layer_input`), and
/// checks the counts this engine compiles in (ngram_size 3, heads_per_ngram 8, conv_kernel 4, the PLE at
/// layer 1 only).  `n_embd` and `hc` are the model's (ModelGeometry).  Returns false with `err` on a
/// contradiction.  A file without the keys (Qwen3.8's second shard alone) leaves Qwen3.8-Flash-Next's
/// constants and sets `found` false.
bool ple_from_gguf(const std::string& gguf_path, int n_embd, int hc, PleGeometry& g, PleConsts& c, bool& found,
                   std::string& err);

/// `mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])` in uint64.
///
/// Exposed separately so a test can assert the XOR STRUCTURE directly rather than only its consequences.
uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n);

/// The sixteen row indices per token.  `qwen4exp.cpp` L1092-1124.
///
///   tokens  (n_tokens,)      the ubatch's own tokens
///   prev    (n_tokens, 2)    predecessors OLDEST FIRST, `TOKEN_NULL` where there is none
///   out     (n_tokens, 16)   row indices into the PLE table
///
/// The window is built once per token and then only its PREFIXES are used, which is what makes the bigram
/// heads (0..7) and the trigram heads (8..15) agree about the recent history.
void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);

/// The IQ4_NL codebook: `{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`,
/// which is `kvalues_iq4nl` from `ggml-common.h` L1121 and also the manifest's `codebooks.IQ4NL`.
///
/// There is NO `-8` in this version of ggml.  Some releases of `dequantize_row_iq4_nl` subtract 8 from the
/// codebook value; at 3cf03257 they do not, and the difference would shift every one of the 51.2e9 elements.
int iq4nl_code(int code);

/// One 90-byte row -> 160 floats.  The canonical rule `value = cb[code] * scale + offset` with offset 0,
/// because IQ4_NL has no min term (`has_offset` is false in the manifest).
///
/// THE NIBBLE ORDER IS SPLIT-HALF, NOT INTERLEAVED, and that is the trap here.  `dequantize_row_iq4_nl` is
///     y[j]           = d * kvalues[qs[j] & 0xf];
///     y[j + QK4_NL/2] = d * kvalues[qs[j] >> 4];
/// so byte j carries elements j and j+16 - NOT 2j and 2j+1, which is the natural reading and which produces
/// a perfectly plausible embedding of the wrong 160 values.
void iq4nl_dequant_row(const uint8_t* row, float* out160);

/// The table types the reader decodes: IQ4_NL (unsloth's n-gram table), Q4_0 and Q4_1 (llama.cpp's Q3 and lower
/// quants of it), Q5_0 (ggml-org's Q4_K_M), Q5_1, Q8_0, F16, BF16 and F32.  Bytes of one `head_dim`-element row, 0 for an unsupported type.
uint32_t ple_row_bytes(uint32_t ggml_type, int head_dim);
/// One row of `head_dim` elements of type `ggml_type` -> floats, times `scale` when `scale != 1` (the table's
/// optional `per_layer_token_embd.scale`, which llama.cpp applies after the gather).
void ple_dequant_row(uint32_t ggml_type, const uint8_t* row, int head_dim, float scale, float* out);

/// How the table's rows are read (plan v0.3 P2). `Direct` is the default: unbuffered 4 KiB reads from the SSD,
/// so the table never occupies RAM or the OS file cache. `Mmap` is the earlier memory-mapped path, kept as the
/// A/B arm; it returns the same bytes.
///
/// NEVER KEEP THE SHARD MAPPED WHILE READING IT DIRECT: a live section on the same file serializes the unbuffered
/// reads (311 -> 1,575 us per token, bench/results/2026-09-23-p2-ssd-direct). Direct mode drops its own mapping
/// after the header parse; nothing else in the process may hold one.
enum class PleIo { Direct, Mmap };

struct PleIoOptions {
    PleIo mode = PleIo::Direct;
    uint32_t max_inflight = 64;      ///< outstanding SSD reads (decode needs 16; prefill chunks use more)
    uint64_t cache_rows = 1u << 20;  ///< bounded row cache: 1,048,576 rows x 90 B ~ 95 MB; 0 disables
    bool io_thread = true;           ///< reads submitted by a worker thread, not the caller
};

/// The PLE table.  Held by pointer-to-impl so this header does not drag `<windows.h>` into every
/// translation unit that wants the hash.
class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Open with an explicit I/O mode. The two-argument `open` below is the default (Direct).
    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);

    /// The split the plan asks for: `issue` as soon as the token id is known, `collect` just before layer 1
    /// needs the rows. `gather` is `issue` followed by `collect`. In Mmap mode `issue` only prefetches.
    bool issue(const uint32_t* rows16);
    bool collect(float* out2560, std::string& err);
    /// Plan v0.3 P5: the rows of `n_tokens` tokens (16 each, `rows` token-major) into `out` (2560 floats per token),
    /// as ONE reader request - page dedupe and sort across the whole batch, the reader's full queue depth.  Not
    /// while a single-token `issue` is pending.  The mapped mode gathers row by row.
    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err);
    /// `gather_batch` in two halves, for a verify window: `issue_batch` starts the reads (from the drive they run on
    /// the reader's thread) and returns at once, so the GPU can start the window; `collect_batch` waits for them and
    /// writes the rows, the same bits as `gather_batch`. Nothing else may use the table in between.
    bool issue_batch(const uint32_t* rows, size_t n_tokens, std::string& err);
    bool collect_batch(float* out, std::string& err);

    /// Fault injection (Direct mode): every row read completes no earlier than `us` after issue.
    void set_injected_delay_us(double us);

    /// Maps the ORIGINAL second GGUF shard read-only.  The tensor's data does NOT start at file offset 0:
    /// the manifest's `shard2_tensor.offset` is relative to the GGUF's DATA SECTION, and the header before it
    /// is 192 bytes.  Reading at 0 would silently decode the header plus 192 bytes of shifted rows - still
    /// plausible IQ4_NL, which is why the reader takes the offset from a real GGUF parse (`GgufFile`, the
    /// project's validated reader) and checks that the tensor exactly fills the rest of the file.
    bool open(const std::string& gguf_path, std::string& err);
    /// Reads the whole table into RAM on a thread of its own (64 MiB sequential reads), while the rows keep coming
    /// from the drive; the next gather after it is read takes it over, and every row is then a copy out of RAM: no
    /// read from the drive while decoding, where each verify window waited for its rows (several ms a window on a
    /// slow disk).  The RAM is allocated here, so false (with `err`) when it is not there.
    bool load_ram(std::string& err);
    uint64_t table_bytes() const;
    bool in_ram() const;
    /// 0 not asked, 1 reading, 2 in RAM, 3 the read failed (the rows stay on the drive)
    int ram_state() const;
    void close();
    bool is_open() const;
    uint64_t rows() const;
    /// The table's own row width (its shape[0]) and type, known after `open`.  A gather writes
    /// PLE_N_HEADS * head_dim() floats per token.
    int head_dim() const;
    uint32_t type() const;
    float scale() const;

    /// 16 row indices -> 2560 floats.  The gathered rows are flattened HEAD-SLOWEST: row h's 160 values
    /// occupy `out[h*160, (h+1)*160)`, which is what `ggml_get_rows` does and what makes the result a plain
    /// n_embd-wide vector for the block that consumes it.
    void gather(const uint32_t* rows16, float* out2560) const;

    /// One row -> 160 floats, for diagnostics and for the parity test's oracle comparison.
    void read_row(uint32_t row, float* out160) const;

    /// Bytes actually touched since `open`, for the "how often is it not ready" measurement P2.S4 asks for.
    uint64_t bytes_read() const;

    /// One line of reader statistics (Direct mode), e.g. for --stats. Empty in Mmap mode.
    std::string io_report() const;
    PleIo mode() const;

private:
    void adopt_ram() const;   // takes over the table `load_ram` read, between tokens
    struct Impl;
    Impl* impl_ = nullptr;
};

// ================================ THE PLE GATHER'S PREFETCH, AND ITS A/B ARM ================================
//
// `gather` issues its sixteen row reads as sixteen SEPARATE page faults into a 26.8 GB mapping, which measured
// **2.10-2.61 ms per token** and is second only to the layer loop among the token's avoidable terms. The table
// is 90 B per row, so the sixteen rows are 1,440 B - 0.5 MB/s, which is latency and not bandwidth, and it is
// because the sixteen pages are taken one at a time. `PrefetchVirtualMemory` issues them in one call.
//
// **THIS SWITCH EXISTS SO THE CLAIM CAN BE MEASURED RATHER THAN ASSERTED.** Cross-build comparisons in this
// project have repeatedly turned out to be machine drift - `LAYERS` alone moves 48.9 -> 52.3 between runs of
// one binary - so the two arms are alternated inside one session. Off is `--no-ple-prefetch`.
void ple_prefetch_enable(bool on);
bool ple_prefetch_enabled();

// ---- NOTE ON `madvise(MADV_RANDOM)` ------------------------------------------------------------------
// P2.S4 asks for `madvise(MADV_RANDOM)` on the mapping, and on Linux that is exactly right: a token gathers
// 16 rows scattered over 28.8 GB, so read-ahead is pure waste and would evict useful pages.
//
// THERE IS NO LINUX, SO THERE IS NO MADV_RANDOM HERE.  Windows has no equivalent of the advice - the closest
// is `FILE_FLAG_RANDOM_ACCESS` at CreateFile time, which suppresses the cache-manager's read-ahead for the
// whole handle, and `PrefetchVirtualMemory` for the positive case.  `GgufFile` opens with neither, so this
// build gets the DEFAULT sequential read-ahead on a random access pattern.  Saying so is the point: a
// comment claiming MADV_RANDOM here would be a comment about code that does not run.  On Linux the advice
// belongs in `GgufFile::open`, which this module does not own.
// ------------------------------------------------------------------------------------------------------

}  // namespace strata::kernels
