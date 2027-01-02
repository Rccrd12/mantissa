// expert_stay.inc - an absent expert the GPU brings in from the pinned RAM stays in the VRAM (members of Engine, included by
// nemochonk_main.cu after expert_store.inc; k_tok_pick in token_kernels.cuh is the GPU's part).
//
// Without it such an expert crosses the link for its product alone, into a buffer the next step writes over, and again when
// the cache takes it in (tok_admit, copy_in_host).  Here a few of the cache's slots are kept free: an expert picked enough to
// take the place of the cache's least picked one is brought to one of them, and the cache has it from the next step on.
//
// The GPU picks the experts by itself, so what it needs is there before a step: which experts may stay (a bit of the table it
// finds them with) and the free slots, which its layers take in turn.  The host hears where each one went with the picks.  It
// has the last word, after the step: one that two rows brought in, or that was changing place in the RAM, leaves its slot free.
// Then the experts picked least leave as many slots: each goes straight to a place of the pinned RAM, those the ones that
// came left above all, and its slot is free once it is there.  As long as it takes the host's lane reads it where it goes
// (store_on_way).
//
// The idea is PhorelStrata's (https://github.com/phorel/phorelstrata, give_slot in engine/src/poly/nemochonk.cpp at 53bd80a3a),
// whose host picks the slot as each layer runs.
//
// On 10,000 tokens' picks recorded from the model and replayed without a GPU (1,900 slots, half of the absent experts the GPU's)
// 9 to 10% fewer experts cross the link and 1.4 to 3.8 more of a token's 280 are found in the VRAM.  On an RTX
// 5070 Laptop that is no faster: 80.7 tok/s against 80.6 with Gyro-S, 57.7 against 57.7 with IQ3_XXS (2027-01-02).  No other
// card has been measured.
//
//   NEMO_STAY=0/1    off or on, with NEMO_LINK (off: no faster where it was measured)
//   NEMO_STAY_SLOTS  how many slots are kept free (24, 32 at most)

    struct {
        bool on = false;
        int most = 24;
        std::vector<int> free;             // the slots kept free, those an expert is still leaving too
        std::vector<char> kept;            // [n_slots] and whether each one is
        std::vector<char> may;             // [moe * n_expert] the experts that may stay, as the GPU's table has them
        std::vector<uint32_t> need;        // by size: the picks that takes
        struct Came { int li, e, sl; };
        std::vector<Came> came;            // the last step's
        long offered = 0, stayed = 0;
    } stay;
    bool stays() const { return stay.on && adm_async; }
    bool stay_kept(int sl) const { return sl < (int) stay.kept.size() && stay.kept[sl]; }
    void stay_init() {
        if (!store.on || !env_on("NEMO_STAY", false)) return;
        stay.on = true;
        stay.most = env_int("NEMO_STAY_SLOTS", stay.most, 1, nemo::TOK_STAY);
        stay.may.assign(tok.where.size(), 0);
        stay.need.assign(sizes.bytes.size(), UINT32_MAX);   // (none until the first step has freed some slots)
        CK(cudaMalloc(&tok.stay, nemo::TOK_STAY * sizeof(int2)));
        CK(cudaMemset(tok.stay, 0xff, nemo::TOK_STAY * sizeof(int2)));
    }
    // (the picks count less from now on)
    void stay_fade(int sh) {
        for (uint32_t& n : stay.need)
            if (n != UINT32_MAX) n = std::max(PICK, n >> sh);
    }
    bool stay_free(int sl) const { return slot_key[sl] < 0 && sl < n_slots - lent && !shut(sl); }
    // the step's free slots, those of a size next to each other: a row looks at every T-th
    void stay_offer() {
        if (!stays()) return;
        int n = 0;
        for (int c = 0; c < (int) sizes.bytes.size(); ++c)
            for (const int sl : stay.free)
                if (n < nemo::TOK_STAY && slot_cls[sl] == c && stay_free(sl) && !adm_busy[sl]) tok.in->stay[n++] = {sl, c};
        for (; n < nemo::TOK_STAY; ++n) tok.in->stay[n] = {-1, -1};
    }
    // the experts of the pinned RAM that one more pick makes worth a slot (tok_admit's rule); the ones that changed into ch
    void stay_flags(std::vector<int>& ch) {
        if (!stays()) return;
        for (size_t m = 0; m < tok.moe.size(); ++m) {
            const uint32_t need = stay.need[L[tok.moe[m]].cls], *f = freq.data() + (size_t) tok.moe[m] * n_expert;
            const int* where = tok.where.data() + m * n_expert;
            char* may = stay.may.data() + m * n_expert;
            int other = 0;
            for (int e = 0; e < n_expert; ++e) other |= may[e] ^ (char) (where[e] < -1 && f[e] >= need);
            for (int e = 0; other && e < n_expert; ++e)
                if (const char now = where[e] < -1 && f[e] >= need; may[e] != now) {
                    may[e] = now;
                    ch.push_back((int) (m * n_expert) + e);
                }
        }
    }
    // a step is done: the experts that came to a free slot are the cache's, and others leave it as many
    void stay_step() {
        if (!stays()) return;
        stay.offered += (long) stay.came.size();
        for (const auto& [li, e, sl] : stay.came) {
            const int x = tok.nth[li] * n_expert + e, key = li << 16 | e, entry = store.of[x];
            if (slot_of.count(key) || store.state[x] != 2 || entry >= store.cap ||
                std::any_of(adm_jobs.begin(), adm_jobs.end(), [&, li = li, e = e](const auto& j) { return j->li == li && j->e == e; }))
                continue;
            slot_key[sl] = key;
            slot_used[sl] = ++tick;
            slot_of[key] = sl;
            store_leaves(x);
            store_free(entry);
            tok.missed.erase(std::remove(tok.missed.begin(), tok.missed.end(), std::pair<int, int>(li, e)), tok.missed.end());
            ++misses;
            ++stay.stayed;
            if (probe.on) stay_check(sl, L[li], e, x);
        }
        stay.came.clear();
        const size_t nc = sizes.bytes.size();
        std::vector<int> want(nc), have(nc, 0);
        for (size_t c = 0; c < nc; ++c) want[c] = std::max(1, (int) std::lround(stay.most * sizes.share[c]));
        stay.free.erase(std::remove_if(stay.free.begin(), stay.free.end(), [&](int sl) {
            const bool still = stay_free(sl);
            have[slot_cls[sl]] += still;
            return !still;
        }), stay.free.end());
        stay.kept.assign(n_slots, 0);
        for (const int sl : stay.free) stay.kept[sl] = 1;
        // (by size: picks, last use, slot; tok_admit's order)
        std::vector<std::vector<std::tuple<uint32_t, uint64_t, int>>> out(nc);
        for (int i = 0; i < n_slots - lent; ++i)
            if (!adm_busy[i] && !shut(i) && !stay.kept[i]) out[slot_cls[i]].emplace_back(slot_freq(i), slot_key[i] < 0 ? 0 : slot_used[i] + 1, i);
        for (size_t c = 0; c < nc; ++c) {
            // (an eighth of a size's slots at most)
            const size_t lacks = (size_t) std::max(0, std::min(want[c], (int) out[c].size() / 8) - have[c]), n = std::min(out[c].size(), lacks + 1);
            std::partial_sort(out[c].begin(), out[c].begin() + (long) n, out[c].end());
            for (size_t i = 0; i < lacks; ++i) {
                const int sl = std::get<2>(out[c][i]);
                stay_out(sl);
                stay.kept[sl] = 1;
                stay.free.push_back(sl);
            }
            const uint32_t least = lacks < out[c].size() ? std::get<0>(out[c][lacks]) : 0;
            stay.need[c] = lacks < out[c].size() ? std::max(PICK, least + (least * admit_over >> 4) + 1) : UINT32_MAX;
        }
    }
    // slot sl's expert leaves it for the pinned RAM, in the place of one picked less, or for nowhere
    void stay_out(int sl) {
        const int was = slot_key[sl], x = store_lacks(was);
        if (was < 0) return;
        slot_of.erase(was);
        slot_key[sl] = -1;
        const int entry = x < 0 ? -1 : store_place(L[was >> 16].cls, store_worth(x));
        if (entry < 0) return;
        store_give(entry, x);
        adm_busy[sl] = 1;
        auto j = std::make_unique<AdmJob>();
        j->sl = sl; j->li = -1; j->e = -1; j->buf = -1;
        j->from = nullptr;
        j->entry = entry;
        j->old = x;
        adm_ask(std::move(j));
    }
    // NEMO_LINK_CHECK=1: the expert that stayed has the file's bytes
    void stay_check(int sl, const Layer& l, int e, int x) {
        std::vector<uint8_t> got(l.up_bytes + l.dn_bytes);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(got.data(), slot_ptr(sl), got.size(), cudaMemcpyDeviceToHost));
        probe.want.resize(slot_bytes);
        read_expert(fill_rd, n_bounce - 1, l, e, probe.want.data());
        ++probe.looked;
        if (std::memcmp(got.data(), probe.want.data(), got.size()) != 0 && ++probe.wrong <= 20)
            std::fprintf(stderr, "nemochonk: NEMO_LINK_CHECK: step %u, expert %d: not the file's bytes in the slot it came to\n", tok.seq, x);
    }
