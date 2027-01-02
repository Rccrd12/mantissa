// nemochonk_step_note_test.cpp - what the engine remembers of the graphs on a card they were never run on (step_note.hpp)
#include "step_note.hpp"

#include <cstdio>

static int bad = 0;
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

int main() {
    const std::string file = (std::filesystem::temp_directory_path() / "nemochonk_step_note_test.step").string();
    std::filesystem::remove(file);
    const auto now = [&](const char* key) { nemo::StepNote n; n.open(file, key); return n; };

    nemo::StepNote n = now("2.2.2 75 13010");
    CHECK(n.was.empty() && !n.good() && !n.bad());                 // (the first start)
    n.begin();
    CHECK(now("2.2.2 75 13010").was == "1" && !now("2.2.2 75 13010").bad());   // (it ended in the middle: once more)
    n = now("2.2.2 75 13010");
    n.begin();
    CHECK(now("2.2.2 75 13010").bad());                            // (twice: no more)
    CHECK(!now("2.2.3 75 13010").bad() && now("2.2.3 75 13010").was.empty());   // (another engine, card or driver)
    CHECK(!now("2.2.2 89 13010").bad());
    CHECK(!now("2.2.2 75 1301").bad());
    n.say("yes");
    CHECK(now("2.2.2 75 13010").good() && !now("2.2.2 75 13010").bad() && !now("2.2.2 89 13010").good());
    n.say("no");
    CHECK(now("2.2.2 75 13010").bad() && !now("2.2.2 75 13010").good());
    std::filesystem::remove(file);

    nemo::StepNote none;                                           // (no file to write: nothing is kept)
    none.open("", "2.2.2 75 13010");
    none.begin();
    CHECK(none.was == "1" && !none.bad());
    std::printf(bad ? "%d wrong\n" : "nemochonk_step_note_test: ok\n", bad);
    return bad != 0;
}
