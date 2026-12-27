// slot_plan.hpp - places of the size their experts need, in a piece of memory: the expert cache's in the VRAM, and those
// of the pinned RAM (expert_store.inc).  Host code alone: tests/nemochonk_slot_plan_test.cpp.
//
// A file's layers are quantized differently, so their experts' sizes differ: in places as large as the largest one, a file
// whose experts take 1.6 MiB on average and 1.9 at most holds a sixth fewer.  A size is a class of places, its share of
// them the share of the layers it serves, and the classes take turns through the memory: the last places, which a prompt's
// buffers borrow, are of every class.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace nemo {

constexpr size_t PLACE_UNIT = 256;   // (a place's size and its start are multiples of it)

struct PlaceSizes {
    std::vector<size_t> bytes;   // a class's, the largest first
    std::vector<int> of;         // the class of each layer
    std::vector<double> share;   // of the layers
};
// layers: the bytes of an expert in each layer.  fit: false for one class, the largest's
inline PlaceSizes place_sizes(const std::vector<size_t>& layers, bool fit) {
    PlaceSizes p;
    p.of.assign(layers.size(), 0);
    std::vector<size_t> sizes;
    for (size_t b : layers) sizes.push_back((b + PLACE_UNIT - 1) / PLACE_UNIT * PLACE_UNIT);
    std::vector<size_t> down = sizes;
    std::sort(down.begin(), down.end(), std::greater<>());
    for (size_t b : down)   // (sizes within 2% of each other: one class, the more experts to choose from)
        if (p.bytes.empty() || (fit && b < p.bytes.back() / 100 * 98)) p.bytes.push_back(b);
    p.share.assign(p.bytes.size(), 0.0);
    for (size_t i = 0; i < sizes.size(); ++i) {
        int c = (int) p.bytes.size() - 1;
        while (p.bytes[c] < sizes[i]) --c;
        p.of[i] = c;
        p.share[c] += 1.0 / (double) sizes.size();
    }
    return p;
}

struct Places {
    std::vector<size_t> at;     // where each one starts, and the end of the last
    std::vector<uint8_t> cls;
    int n() const { return (int) cls.size(); }
    // the first of the last places that hold `need` bytes together; -1: all of them don't
    int tail(size_t need) const {
        if (need > at.back()) return -1;
        return (int) (std::upper_bound(at.begin(), at.end(), at.back() - need) - at.begin()) - 1;
    }
};
// as many as `room` bytes hold, at most `most`
inline Places deal_places(const PlaceSizes& p, size_t room, size_t most = (size_t) 1 << 30) {
    Places r;
    r.at.push_back(0);
    std::vector<double> due(p.bytes.size(), 0.0);
    while (!due.empty() && r.cls.size() < most) {
        for (size_t c = 0; c < due.size(); ++c) due[c] += p.share[c];
        const size_t c = (size_t) (std::max_element(due.begin(), due.end()) - due.begin());
        if (r.at.back() + p.bytes[c] > room) break;
        due[c] -= 1.0;
        r.at.push_back(r.at.back() + p.bytes[c]);
        r.cls.push_back((uint8_t) c);
    }
    return r;
}

}  // namespace nemo
