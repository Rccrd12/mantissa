// step_note.hpp - how token_step.inc's graphs went on a card nobody had run them on (step_check.inc), in one line of a file
// beside NEMO_PICKS: the engine's version, the card's generation and the driver, then yes, no, or how many starts tried them
// without getting to the end.  Another engine, card or driver tries again.  Host code alone: tests/nemochonk_step_note_test.cpp.
#pragma once

#include <filesystem>
#include <fstream>
#include <string>

namespace nemo {

struct StepNote {
    std::string path, key;   // (no path: nothing is kept)
    std::string was;         // what the file said of this key, "" nothing
    void open(const std::string& file, const std::string& about) {
        path = file, key = about, was.clear();
        if (path.empty()) return;
        std::ifstream f(at());
        std::string line;
        if (!std::getline(f, line)) return;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.rfind(key + " ", 0) == 0) was = line.substr(key.size() + 1);
    }
    bool good() const { return was == "yes"; }
    // it went wrong, or two starts ended in the middle (a crash; one may be the user closing Mantissa)
    bool bad() const { return was == "no" || was == "2"; }
    void say(const std::string& how) {
        was = how;
        if (path.empty()) return;
        std::ofstream f(at(), std::ios::trunc);
        f << key << ' ' << how << '\n';
    }
    void begin() { say(was == "1" ? "2" : "1"); }

private:
    std::filesystem::path at() const { return std::filesystem::path(std::u8string(path.begin(), path.end())); }
};

}   // namespace nemo
