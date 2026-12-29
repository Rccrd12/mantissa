// src/platform/chat_file.cpp - see include/strata/platform/chat_file.hpp.
#include "strata/platform/chat_file.hpp"

#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::platform {
namespace {

constexpr uint32_t kPage = 4096;
constexpr uint64_t kPiece = 4u << 20;       // a read or a write (an SSD is much slower in small ones)
constexpr uint32_t kVersion = 1;            // of this layout
constexpr char kMagic[8] = {'M', 'T', 'S', 'C', 'H', 'A', 'T', 0};
constexpr int kReadMs = 60000;              // a read this late is a disk that does not answer

uint64_t up(uint64_t n, uint64_t to) { return (n + to - 1) / to * to; }

// A sum that any changed byte changes: four lanes of 64-bit words, each step a bijection of its lane (an odd factor), so
// one wrong word is never missed.  ~20 GB/s on one core.
uint64_t sum64(const void* data, size_t n) {
    constexpr uint64_t K = 0x9e3779b97f4a7c15ull;
    uint64_t h[4] = {K, K * 3, K * 5, K * 7};
    const uint8_t* p = (const uint8_t*) data;
    uint64_t w[4];
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        std::memcpy(w, p + i, 32);
        for (int k = 0; k < 4; ++k) {
            h[k] = (h[k] ^ w[k]) * K;
            h[k] ^= h[k] >> 29;
        }
    }
    if (i < n) {
        std::memset(w, 0, sizeof w);
        std::memcpy(w, p + i, n - i);
        for (int k = 0; k < 4; ++k) h[k] = (h[k] ^ w[k]) * K;
    }
    uint64_t s = n * K;
    for (int k = 0; k < 4; ++k) s = ((s ^ h[k]) * K) ^ (s >> 31);
    return s;
}

struct Header {
    char magic[8];
    uint32_t version, whole;                // whole: 0 while a save is writing
    uint64_t format, slot;
    uint32_t seg, n_seg;
    uint64_t index_at, index_bytes, index_sum;
    uint64_t file_bytes;
    uint64_t sum;                           // of the fields above
};
uint64_t header_sum(const Header& h) { return sum64(&h, offsetof(Header, sum)); }

struct Aligned {                            // a page-aligned buffer, zeroed
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Aligned(size_t bytes) : p((uint8_t*) DirectFile::alloc_aligned((size_t) up(bytes, kPage))), n((size_t) up(bytes, kPage)) {
        if (p != nullptr) std::memset(p, 0, n);
    }
    ~Aligned() { DirectFile::free_aligned(p); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
};

#if defined(_WIN32)
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) std::max(n, 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize(std::wcslen(w.c_str()));
    return w;
}
#endif

void remove_file(const std::string& path) {
#if defined(_WIN32)
    DeleteFileW(wide(path).c_str());
#else
    ::unlink(path.c_str());
#endif
}

bool file_info(const std::string& path, uint64_t& size, uint64_t& time) {
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(wide(path).c_str(), GetFileExInfoStandard, &a)) return false;
    size = ((uint64_t) a.nFileSizeHigh << 32) | a.nFileSizeLow;
    time = ((uint64_t) a.ftLastWriteTime.dwHighDateTime << 32) | a.ftLastWriteTime.dwLowDateTime;
#else
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (uint64_t) st.st_size;
    time = (uint64_t) st.st_mtime;
#endif
    return true;
}

/// A file written past the system's cache: aligned offsets, lengths and buffers.
class DirectWriter {
public:
    ~DirectWriter() { close(); }
    bool open(const std::string& path, std::string& err) {
#if defined(_WIN32)
        h_ = CreateFileW(wide(path).c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                         FILE_FLAG_NO_BUFFERING, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { err = "cannot write " + path + " (error " + std::to_string(GetLastError()) + ")"; return false; }
#else
        fd_ = -1;
#if defined(O_DIRECT)
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0600);
#endif
        if (fd_ < 0) fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);   // (a file system without direct writes)
        if (fd_ < 0) { err = "cannot write " + path + " (" + std::strerror(errno) + ")"; return false; }
#endif
        return true;
    }
    bool write(uint64_t at, const void* p, uint32_t n, std::string& err) {
#if defined(_WIN32)
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof ov);
        ov.Offset = (DWORD) (at & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (at >> 32);
        DWORD got = 0;
        if (WriteFile(h_, p, n, &got, &ov) && got == n) return true;
        err = "writing failed (error " + std::to_string(GetLastError()) + ")";
#else
        uint32_t done = 0;
        while (done < n) {
            const ssize_t w = ::pwrite(fd_, (const uint8_t*) p + done, n - done, (off_t) (at + done));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) break;
            done += (uint32_t) w;
        }
        if (done == n) return true;
        err = std::string("writing failed (") + std::strerror(errno) + ")";
#endif
        return false;
    }
    bool resize(uint64_t bytes) {
#if defined(_WIN32)
        FILE_END_OF_FILE_INFO e;
        e.EndOfFile.QuadPart = (LONGLONG) bytes;
        return SetFileInformationByHandle(h_, FileEndOfFileInfo, &e, sizeof e) != 0;
#else
        return ::ftruncate(fd_, (off_t) bytes) == 0;
#endif
    }
    bool flush() {
#if defined(_WIN32)
        return FlushFileBuffers(h_) != 0;
#else
        return ::fsync(fd_) == 0;
#endif
    }
    void close() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
    }

private:
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

struct IndexOut {
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) {
        const size_t at = b.size();
        b.resize(at + n);
        if (n > 0) std::memcpy(b.data() + at, p, n);
    }
    void u64(uint64_t v) { raw(&v, 8); }
};
struct IndexIn {
    const uint8_t* p;
    size_t n, at = 0;
    bool ok = true;
    bool raw(void* d, size_t k) {
        if (!ok || k > n - at) return ok = false;
        if (k > 0) std::memcpy(d, p + at, k);
        at += k;
        return true;
    }
    uint64_t u64() { uint64_t v = 0; raw(&v, 8); return v; }
    /// a count of things of `each` bytes that the rest can hold
    uint64_t count(size_t each) {
        const uint64_t c = u64();
        if (ok && c > (n - at) / each) ok = false;
        return ok ? c : 0;
    }
};

struct PartAt { uint64_t at, sum; };

int64_t rows_of(int64_t tokens, uint32_t step) { return (tokens + step - 1) / step; }

/// Where stream s starts in a segment.
uint64_t stream_at(const ChatFormat& f, size_t s) {
    uint64_t at = 0;
    for (size_t i = 0; i < s; ++i) at += up(f.streams[i].bytes * (f.seg / f.streams[i].step), 64);
    return at;
}

}  // namespace

uint64_t ChatFormat::slot() const { return std::max<uint64_t>(up(stream_at(*this, streams.size()), kPage), kPage); }

uint64_t ChatFormat::hash() const {
    std::string s = print + "|" + std::to_string(seg);
    for (const ChatStream& x : streams) s += "|" + std::to_string(x.bytes) + "/" + std::to_string(x.step);
    return sum64(s.data(), s.size());
}

// ------------------------------------------------------------------------------------------------ reading
struct ChatFile::Impl {
    DirectFile file;
    ChatFormat f;
    uint64_t slot = 0;
    std::vector<uint64_t> sums;             // each segment's
    std::vector<PartAt> at;                 // each part's place and sum

    /// Bytes [at, at + n) into an aligned buffer, all of its pieces in flight at once.
    bool read(uint64_t from, uint8_t* to, uint64_t n, std::string& err) {
        const uint64_t all = up(n, kPage);
        int out = 0;
        bool ok = true;
        for (uint64_t o = 0; o < all && ok; o += kPiece) {
            ok = file.submit(from + o, to + o, (uint32_t) std::min(kPiece, all - o), o, err);
            out += ok;
        }
        return collect(out, [&](uint64_t o, uint32_t got) { return o + got >= std::min(n, o + kPiece); }, err) && ok;
    }

    /// Waits for `out` reads; `whole(tag, bytes)` says whether one brought all it was asked.
    template <class Whole>
    bool collect(int out, const Whole& whole, std::string& err) {
        bool ok = true;
        while (out > 0) {
            Completion c[16];
            const int n = file.wait(c, 16, kReadMs);
            if (n <= 0) { err = "the disk does not answer"; return false; }
            for (int i = 0; i < n; ++i) {
                if (c[i].tag == DirectFile::WAKE_TAG) continue;
                --out;
                if (!c[i].ok || !whole(c[i].tag, c[i].bytes)) { ok = false; err = "the file is cut short"; }
            }
        }
        return ok;
    }
};

ChatFile::ChatFile() : impl_(new Impl) {}
ChatFile::~ChatFile() = default;
uint64_t ChatFile::bytes() const { return impl_->file.is_open() ? impl_->file.size() : 0; }

bool ChatFile::open(const std::string& path, const ChatFormat& f, std::string& err) {
    err.clear();
    ids_.clear();
    pictures_.clear();
    parts_.clear();
    Impl& m = *impl_;
    m.f = f;
    m.slot = f.slot();
    m.sums.clear();
    m.at.clear();
    m.file.close();
    uint64_t size = 0, time = 0;
    if (!file_info(path, size, time)) return false;     // (none: nothing to say)
    const auto no = [&](const std::string& why) {
        m.file.close();
        ids_.clear();
        pictures_.clear();
        parts_.clear();
        err = why;
        return false;
    };
    if (!m.file.open(path, err)) return no(err);
    if (m.file.size() < kPage) return no("not a whole file");
    Aligned page(kPage);
    if (page.p == nullptr) return no("no memory");
    if (!m.read(0, page.p, kPage, err)) return no(err);
    Header h;
    std::memcpy(&h, page.p, sizeof h);
    if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kVersion || h.sum != header_sum(h)) return no("not a file of this version");
    if (h.whole != 1) return no("a save that did not end");
    if (h.format != f.hash() || h.slot != m.slot || h.seg != f.seg) return no("saved by another engine, model or KV format");
    if (h.file_bytes != m.file.size() || h.index_at != kPage + (uint64_t) h.n_seg * h.slot || h.index_bytes > (1ull << 32) ||
        h.index_at + h.index_bytes > h.file_bytes)
        return no("not a whole file");
    Aligned ix((size_t) h.index_bytes);
    if (ix.p == nullptr) return no("no memory");
    if (!m.read(h.index_at, ix.p, h.index_bytes, err)) return no(err);
    if (sum64(ix.p, (size_t) h.index_bytes) != h.index_sum) return no("its index is damaged");
    IndexIn in{ix.p, (size_t) h.index_bytes};
    ids_.resize((size_t) in.count(4));
    in.raw(ids_.data(), ids_.size() * 4);
    pictures_.resize((size_t) in.count(16));
    for (ChatPicture& p : pictures_) { p.start = (int64_t) in.u64(); p.hash = in.u64(); }
    parts_.resize((size_t) in.count(40));
    m.at.resize(parts_.size());
    for (size_t i = 0; i < parts_.size(); ++i) {
        parts_[i].tokens = (int64_t) in.u64();
        parts_[i].what = (uint32_t) in.u64();
        parts_[i].bytes = in.u64();
        m.at[i].at = in.u64();
        m.at[i].sum = in.u64();
        if (parts_[i].tokens < 0 || parts_[i].tokens > (int64_t) ids_.size() || m.at[i].at % kPage != 0 ||
            m.at[i].at > h.file_bytes || parts_[i].bytes > h.file_bytes - m.at[i].at)
            in.ok = false;
    }
    m.sums.resize((size_t) in.count(8));
    in.raw(m.sums.data(), m.sums.size() * 8);
    if (!in.ok || m.sums.size() != h.n_seg || (int64_t) h.n_seg != rows_of((int64_t) ids_.size(), f.seg)) return no("its index is damaged");
    return true;
}

bool ChatFile::rows(int64_t from, const std::function<bool(size_t, int64_t, int64_t, const void*)>& put, std::string& err) {
    Impl& m = *impl_;
    if (!m.file.is_open()) { err = "no file"; return false; }
    const int64_t L = (int64_t) ids_.size(), seg = m.f.seg, n_seg = (int64_t) m.sums.size();
    from = std::clamp<int64_t>(from, 0, L);
    const int64_t first = from / seg;
    if (from >= L || first >= n_seg) return true;
    // a few segments on their way while one is used
    constexpr int kAhead = 3;
    const int bufs = (int) std::min<int64_t>(kAhead, n_seg - first);
    Aligned mem((size_t) (m.slot * (uint64_t) bufs));
    if (mem.p == nullptr) { err = "no memory"; return false; }
    const int pieces = (int) ((m.slot + kPiece - 1) / kPiece);
    std::vector<int> left((size_t) bufs, 0);     // pieces still to come of the segment in each buffer
    int out = 0;
    bool ok = true;
    const auto ask = [&](int64_t k) {
        const int b = (int) ((k - first) % bufs);
        left[(size_t) b] = 0;
        for (int i = 0; i < pieces && ok; ++i) {
            const uint64_t o = (uint64_t) i * kPiece;
            ok = m.file.submit(kPage + (uint64_t) k * m.slot + o, mem.p + (uint64_t) b * m.slot + o,
                               (uint32_t) std::min(kPiece, m.slot - o), (uint64_t) b * 4096 + (uint64_t) i, err);
            if (ok) { ++left[(size_t) b]; ++out; }
        }
    };
    const auto take = [&](const Completion& c) {
        if (c.tag == DirectFile::WAKE_TAG) return;
        const int b = (int) (c.tag / 4096);
        const uint64_t o = (c.tag % 4096) * kPiece;
        --out;
        --left[(size_t) b];
        if (!c.ok || c.bytes < std::min(kPiece, m.slot - o)) { ok = false; err = "the file is cut short"; }
    };
    for (int64_t k = first; k < std::min(n_seg, first + bufs); ++k) ask(k);
    for (int64_t k = first; k < n_seg && ok; ++k) {
        const int b = (int) ((k - first) % bufs);
        while (left[(size_t) b] > 0 && ok) {
            Completion c[16];
            const int n = m.file.wait(c, 16, kReadMs);
            if (n <= 0) { ok = false; err = "the disk does not answer"; }
            for (int i = 0; i < n; ++i) take(c[i]);
        }
        if (!ok) break;
        const uint8_t* at = mem.p + (uint64_t) b * m.slot;
        if (sum64(at, (size_t) m.slot) != m.sums[(size_t) k]) { ok = false; err = "part of it is damaged"; break; }
        const int64_t end = std::min(L, (k + 1) * seg);
        for (size_t s = 0; s < m.f.streams.size() && ok; ++s) {
            const ChatStream& x = m.f.streams[s];
            const int64_t base = k * (seg / x.step), row = std::max(base, from / x.step), to = rows_of(end, x.step);
            if (to > row && !put(s, row, to - row, at + (uint64_t) (row - base) * x.bytes)) {
                ok = false;
                err = "putting its rows back failed";
            }
            at += up(x.bytes * (uint64_t) (seg / x.step), 64);
        }
        if (ok && k + bufs < n_seg) ask(k + bufs);
    }
    while (out > 0) {                            // (no read may land in memory given back)
        Completion c[16];
        const int n = m.file.wait(c, 16, kReadMs);
        if (n <= 0) break;
        for (int i = 0; i < n; ++i) take(c[i]);
    }
    if (out > 0) mem.p = nullptr;                // (a disk that never answered: the memory stays its own)
    return ok;
}

bool ChatFile::part(size_t i, void* dst, std::string& err) {
    Impl& m = *impl_;
    if (!m.file.is_open() || i >= parts_.size()) { err = "no such part"; return false; }
    const uint64_t n = parts_[i].bytes;
    if (n == 0) return true;
    Aligned b((size_t) n);
    if (b.p == nullptr) { err = "no memory"; return false; }
    if (!m.read(m.at[i].at, b.p, n, err)) return false;
    if (sum64(b.p, (size_t) n) != m.at[i].sum) { err = "part of it is damaged"; return false; }
    std::memcpy(dst, b.p, (size_t) n);
    return true;
}

// ------------------------------------------------------------------------------------------------ saving
ChatSaveResult chat_save(const std::string& path, const ChatFormat& f, const ChatSave& in, ChatSaved& out, std::string& err) {
    out = ChatSaved{};
    err.clear();
    for (const ChatStream& s : f.streams)
        if (s.step == 0 || f.seg % s.step != 0) { err = "a segment does not hold whole rows"; return ChatSaveResult::failed; }
    const int64_t L = (int64_t) in.ids.size(), seg = f.seg;
    if (L < 1) { err = "nothing to save"; return ChatSaveResult::failed; }
    const uint64_t slot = f.slot();
    const int64_t n_seg = rows_of(L, f.seg);
    // the index' size is known before it is written, so the parts' places are too
    const uint64_t index_bytes = 8 + (uint64_t) L * 4 + 8 + in.pictures.size() * 16 + 8 + in.parts.size() * 40 + 8 + (uint64_t) n_seg * 8;
    const uint64_t index_at = kPage + (uint64_t) n_seg * slot;
    std::vector<PartAt> at(in.parts.size());
    uint64_t end = up(index_at + index_bytes, kPage);
    for (size_t i = 0; i < in.parts.size(); ++i) {
        at[i] = {end, sum64(in.parts[i].data, (size_t) in.parts[i].bytes)};
        end = up(end + in.parts[i].bytes, kPage);
    }
    out.bytes = end;
    if (in.max_bytes > 0 && end > in.max_bytes) return ChatSaveResult::too_large;

    // what the file there holds already: the segments whole before the first token (or picture) that differs
    std::vector<uint64_t> sums((size_t) n_seg, 0);
    int64_t keep = 0;
    {
        ChatFile old;
        std::string why;
        if (old.open(path, f, why)) {
            int64_t same = 0;
            const int64_t m = std::min<int64_t>(L, (int64_t) old.ids().size());
            while (same < m && old.ids()[(size_t) same] == in.ids[(size_t) same]) ++same;
            const auto differs = [&](const std::vector<ChatPicture>& a, const std::vector<ChatPicture>& b) {
                for (const ChatPicture& p : a)
                    if (p.start < same && std::find(b.begin(), b.end(), p) == b.end()) same = std::max<int64_t>(p.start, 0);
            };
            differs(old.pictures(), in.pictures);
            differs(in.pictures, old.pictures());
            keep = std::min(same / seg, n_seg);
            ChatFile::Impl& o = *old.impl_;
            std::copy_n(o.sums.begin(), (size_t) keep, sums.begin());
        }
    }
    out.kept = keep * seg;

    DirectWriter w;
    if (!w.open(path, err)) return ChatSaveResult::failed;
    Aligned buf((size_t) std::max(slot, kPiece));
    const auto give_up = [&](ChatSaveResult r) {
        w.close();
        remove_file(path);
        return r;
    };
    if (buf.p == nullptr) { err = "no memory"; return give_up(ChatSaveResult::failed); }
    const auto head = [&](uint32_t whole, uint64_t index_sum) {
        Header h{};
        std::memcpy(h.magic, kMagic, 8);
        h.version = kVersion;
        h.whole = whole;
        h.format = f.hash();
        h.slot = slot;
        h.seg = f.seg;
        h.n_seg = (uint32_t) n_seg;
        h.index_at = index_at;
        h.index_bytes = index_bytes;
        h.index_sum = index_sum;
        h.file_bytes = end;
        h.sum = header_sum(h);
        std::memset(buf.p, 0, kPage);
        std::memcpy(buf.p, &h, sizeof h);
        out.written += kPage;
        return w.write(0, buf.p, kPage, err) && (w.flush() || (err = "writing failed", false));
    };
    bool stopped = false;
    // `n` bytes of buf to `to`, in pieces
    const auto put = [&](uint64_t to, uint64_t n) {
        n = up(n, kPage);
        for (uint64_t o = 0; o < n; o += kPiece) {
            if (in.stop && in.stop()) { stopped = true; return false; }
            const uint32_t k = (uint32_t) std::min(kPiece, n - o);
            if (!w.write(to + o, buf.p + o, k, err)) return false;
            out.written += k;
        }
        return true;
    };
    const auto ended = [&] { return give_up(stopped ? ChatSaveResult::stopped : ChatSaveResult::failed); };

    if (!head(0, 0)) return ended();
    for (int64_t k = keep; k < n_seg; ++k) {
        std::memset(buf.p, 0, (size_t) slot);
        const int64_t to = std::min(L, (k + 1) * seg);
        uint8_t* p = buf.p;
        for (size_t s = 0; s < f.streams.size(); ++s) {
            const ChatStream& x = f.streams[s];
            const int64_t row = k * (seg / x.step);
            if (!in.rows(s, row, rows_of(to, x.step) - row, p)) { err = "copying its rows failed"; return ended(); }
            p += up(x.bytes * (uint64_t) (seg / x.step), 64);
        }
        sums[(size_t) k] = sum64(buf.p, (size_t) slot);
        if (!put(kPage + (uint64_t) k * slot, slot)) return ended();
    }
    IndexOut ix;
    ix.b.reserve((size_t) index_bytes);
    ix.u64((uint64_t) L);
    ix.raw(in.ids.data(), in.ids.size() * 4);
    ix.u64(in.pictures.size());
    for (const ChatPicture& p : in.pictures) { ix.u64((uint64_t) p.start); ix.u64(p.hash); }
    ix.u64(in.parts.size());
    for (size_t i = 0; i < in.parts.size(); ++i) {
        ix.u64((uint64_t) in.parts[i].tokens);
        ix.u64(in.parts[i].what);
        ix.u64(in.parts[i].bytes);
        ix.u64(at[i].at);
        ix.u64(at[i].sum);
    }
    ix.u64((uint64_t) n_seg);
    ix.raw(sums.data(), sums.size() * 8);
    // any run of bytes through the aligned buffer, a piece at a time
    const auto stream_out = [&](uint64_t to, const uint8_t* p, uint64_t n) {
        for (uint64_t o = 0; o < n; o += kPiece) {
            const uint64_t k = std::min(kPiece, n - o);
            std::memcpy(buf.p, p + o, (size_t) k);
            if (k % kPage != 0) std::memset(buf.p + k, 0, (size_t) (up(k, kPage) - k));
            if (!put(to + o, k)) return false;
        }
        return true;
    };
    if (!stream_out(index_at, ix.b.data(), index_bytes)) return ended();
    for (size_t i = 0; i < in.parts.size(); ++i)
        if (!stream_out(at[i].at, (const uint8_t*) in.parts[i].data, in.parts[i].bytes)) return ended();
    if (!w.resize(end) || !w.flush()) { err = "writing failed"; return ended(); }
    if (!head(1, sum64(ix.b.data(), ix.b.size()))) return ended();
    return ChatSaveResult::saved;
}

// ------------------------------------------------------------------------------------------------ names
std::string chat_file_stamp(const std::string& path) {
    uint64_t size = 0, time = 0;
    if (path.empty() || !file_info(path, size, time)) return path;
    const size_t cut = path.find_last_of("/\\");
    return (cut == std::string::npos ? path : path.substr(cut + 1)) + ":" + std::to_string(size) + ":" + std::to_string(time);
}

bool chat_name_ok(const std::string& name) {
    return !name.empty() && name.size() <= 64 && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

std::string chat_dir() {
#if defined(_WIN32)
    const wchar_t* w = _wgetenv(L"MANTISSA_CHAT_DIR");   // (the ANSI one loses the letters its code page has not)
    if (w == nullptr || *w == 0) return "";
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s((size_t) std::max(n, 1), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.resize(std::strlen(s.c_str()));
    return s;
#else
    const char* e = std::getenv("MANTISSA_CHAT_DIR");
    return e != nullptr ? e : "";
#endif
}

std::string chat_path(const std::string& name) {
    const std::string dir = chat_dir();
    return dir.empty() || !chat_name_ok(name) ? "" : dir + "/" + name + ".chat";
}

}  // namespace strata::platform
