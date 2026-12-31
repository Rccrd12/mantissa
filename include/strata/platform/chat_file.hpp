// include/strata/platform/chat_file.hpp - a conversation's memory in a file, so a long chat comes back after a restart
// without being read again.  Used by every engine whose KV cache is written by position and whose recurrences are not;
// no CUDA here: the engine hands over rows and takes them back through callbacks.
//
// What a conversation leaves behind splits in two (generate.cpp, "--serve's conversation cache"):
//   * ROWS, written once for their position: the KV caches, the indexer's keys.  A stream is one such array, `bytes` for
//     every `step` tokens.  The file holds them in segments of `seg` tokens, all streams of a segment together, so a
//     conversation that grew is saved by writing the segments from where it changed;
//   * PARTS, a copy of "everything so far" at one position: the recurrent states.  They follow the last segment.
//
//   0        the header (4096 bytes): magic, version, the format's print, sizes, sums, and whether the file is whole
//   4096     the segments, `slot()` bytes each
//   ...      the index: the tokens, the pictures among them, the parts' table, each segment's sum
//   ...      the parts
//
// A save marks the file broken, writes, and marks it whole last: a crash or a stop in between costs a chat its file,
// never a wrong answer.  Everything is read and written past the system's file cache (the experts live there), in
// pieces of up to 4 MB, and every piece is checked against its sum before it is used.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::platform {

/// One array of rows: `bytes` for every `step` tokens.
struct ChatStream {
    uint64_t bytes = 0;
    uint32_t step = 1;
};

/// What a file must agree with to be read: the engine, the model and the arrays.
struct ChatFormat {
    std::string print;                  ///< the engine's state version, the model's files, the KV format: in words
    std::vector<ChatStream> streams;
    uint32_t seg = 1024;                ///< tokens a segment holds (a multiple of every step)

    uint64_t slot() const;              ///< a segment's bytes in the file, a multiple of 4096
    uint64_t hash() const;              ///< of the print and the streams
};

struct ChatPicture {
    int64_t start = 0;                  ///< its first position
    uint64_t hash = 0;                  ///< of its embeddings
    bool operator==(const ChatPicture& o) const { return start == o.start && hash == o.hash; }
};

/// A copy of something at `tokens` tokens; `what` is the engine's own name for it.
struct ChatPart {
    int64_t tokens = 0;
    uint32_t what = 0;
    uint64_t bytes = 0;
    const void* data = nullptr;         ///< to write (a save's); a read file's: null
};

struct ChatSave {
    std::vector<int32_t> ids;           ///< the tokens the rows and the last part stand for
    std::vector<ChatPicture> pictures;
    std::vector<ChatPart> parts;
    /// rows [row, row + n) of stream s into dst; rows it does not have are left as they are (zero)
    std::function<bool(size_t s, int64_t row, int64_t n, void* dst)> rows;
    std::function<bool()> stop;         ///< asked between two pieces: true ends the save (and the file)
    uint64_t max_bytes = 0;             ///< larger than this: not saved (0: no limit)
};

struct ChatSaved {
    uint64_t bytes = 0;                 ///< the file's size (also when it was too large)
    uint64_t written = 0;
    int64_t kept = 0;                   ///< tokens whose rows the file had already
};

enum class ChatSaveResult { saved, stopped, too_large, failed };

/// Saves a conversation into `path`: over the file there when it holds the start of the same one, else a new file.
ChatSaveResult chat_save(const std::string& path, const ChatFormat& f, const ChatSave& in, ChatSaved& out, std::string& err);

/// A saved conversation, to read.
class ChatFile {
public:
    ChatFile();
    ~ChatFile();
    ChatFile(const ChatFile&) = delete;
    ChatFile& operator=(const ChatFile&) = delete;

    /// Opens a file and reads its index.  False: none there (`err` empty), or one that cannot be used (`err` says why).
    bool open(const std::string& path, const ChatFormat& f, std::string& err);

    const std::vector<int32_t>& ids() const { return ids_; }
    const std::vector<ChatPicture>& pictures() const { return pictures_; }
    const std::vector<ChatPart>& parts() const { return parts_; }
    uint64_t bytes() const;

    /// The rows of every stream from the one holding token `from` to the end, a segment at a time: `put` gets rows
    /// [row, row + n) of stream s.  False: a piece could not be read, its sum was wrong, or `put` said no.
    bool rows(int64_t from, const std::function<bool(size_t s, int64_t row, int64_t n, const void* src)>& put,
              std::string& err);

    /// Part i's bytes into dst.
    bool part(size_t i, void* dst, std::string& err);

private:
    friend ChatSaveResult chat_save(const std::string&, const ChatFormat&, const ChatSave&, ChatSaved&, std::string&);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<int32_t> ids_;
    std::vector<ChatPicture> pictures_;
    std::vector<ChatPart> parts_;
};

/// A file's name, size and time, for a format's print: another file, or a new one of the same name, is another model.
std::string chat_file_stamp(const std::string& path);

/// Whether `name` can be a conversation's (letters, digits, - and _, 64 at most): it becomes a file's.
bool chat_name_ok(const std::string& name);

/// MANTISSA_CHAT_DIR, where the server keeps the files ("" when it does not), and the file of a conversation in it.
std::string chat_dir();
std::string chat_path(const std::string& name);

}  // namespace strata::platform
