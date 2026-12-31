// expert_store.inc - experts the VRAM doesn't hold, kept in pinned RAM where the GPU reads them by itself (members of
// Engine, included by nemochonk_main.cu before token_step.inc, whose graphs use it).
//
// An absent expert costs the CPU lane some 100 us on a laptop, and a link of 22 GB/s 65.  So a layer's absent experts are
// shared out: k_tok_pick takes some of those that are here for the GPU, a kernel on a branch of the graph brings them into
// the VRAM while the mixer runs, and the lane computes the others at the same time.  A layer's share follows whichever
// ends last, and stays where it is when the mixer does.
//
// The store fills with the experts the lane was asked for, by threads of its own, then keeps the ones picked most: none of
// those in the VRAM's cache, as an expert that goes there leaves its place to the one whose slot it takes, in a prompt's
// passes too.  An entry changes hands between two steps only: the expert it held leaves the GPU's table with a step's first
// kernel, and its bytes are written over once that kernel has run.  An expert that moves is read where it was until it has
// arrived: a few entries of each size are kept free for it to go to, and one that leaves the VRAM is read in the buffer it
// goes through (store_on_way).
//
// Windows lets the GPU have half of the RAM.  What NEMO_LINK_GB asks for past it is ordinary RAM, for the experts picked
// less: the lane alone reads those, and one picked more changes places with a pinned one.  An expert that is nowhere here
// comes from the file, through the system's cache if it is there.
//
// It takes what the experts the VRAM won't hold need, and leaves some of the RAM that is free as the model loads to the
// other programs.  When they want more it gives it back a piece at a time, while it writes and between two requests, and
// takes it again once they have been done with it for a while.
//
// Where some experts fit nowhere here (IQ3_XXS and 32 GB), a step waits for the SSD at each one it picks, and those a text
// needs change with its subject.  So an expert stays here for having been picked lately, rather than often (store_worth); one
// the file gave comes in at once; it is read past the system's file cache (incoming.hpp), which would hold it a second time;
// and the ordinary RAM is lent to the system while nobody reads it (lent_ram.hpp): the other programs find it free, the
// experts are still there if none of them took it.
//
//   NEMO_LINK=0/auto/1-100   off, on (the default with NEMO_STEP's path), or a fixed share of a layer's absent experts in percent
//   NEMO_LINK_GB             the RAM it may take, NEMO_LINK_FREE left to the rest (by default a sixth of the PC's is, 3 GB at least)
//   NEMO_LINK_FREE           GB: with less RAM free than this it gives some back (1.5; 0: never)
//   NEMO_LINK_RECENT=0/1     who was picked lately stays, or who was picked most (on where the experts don't all fit)
//   NEMO_LINK_LEND=0/1       the ordinary RAM lent to the system, and more of it (on with NEMO_LINK_RECENT, on Windows)
//   NEMO_LINK_CHECK=1        after every step some of its experts held against the file, and who is where

    struct ExpertStore {
        bool on = false, adapt = false;
        std::vector<double> share[GRAPH_T + 1];      // by a step's rows and layer with experts: the GPU's part of its absent ones
        int rows = 1;                                // (the last step's)
        long steps_of[GRAPH_T + 1] = {};             // (steps of as many rows)
        std::vector<char> waited;                    // the GPU waited for the lane in the last step
        unsigned* mixed = nullptr;                   // on the GPU: [moe * FLAG] the step whose mixer is done
        volatile unsigned *late = nullptr, *d_late = nullptr;   // [moe * FLAG] host memory: the step whose experts came after it
        int blocks = 3, deep = 2;                    // k_tok_fetch's, and its N
        int cap = 0, more = 0;                       // the experts it can hold: pinned, and after them in ordinary RAM
        std::vector<uint8_t*> at;                    // [cap + more] where each one goes
        std::vector<const uint8_t*> gpu_at;          // [cap] the same as the GPU addresses it
        std::vector<uint8_t> cls, was;               // [cap + more] and its size, as the VRAM's slots have (slot_plan.hpp);
                                                     // before its piece was closed
        const unsigned char** d_at = nullptr;        // on the GPU: at, as it addresses it
        uint8_t* room = nullptr;                     // on the GPU: [GRAPH_T * TOK_OWN] slots, the experts of a layer brought in
        const unsigned char** from = nullptr;        // on the GPU: [GRAPH_T * TOK_OWN] where from, nullptr: none
        cudaStream_t s = nullptr;                    // the branch (only as the graphs are captured)
        cudaEvent_t picked = nullptr, brought = nullptr;
        // an expert here is its layer's place among those with experts * n_expert + its number
        std::vector<int> of, key;                    // expert -> the entry that holds it, -1; entry -> its expert, -1: free
        std::vector<char> state;                     // expert: 1 on its way in or from one entry to another, 2 in
        std::vector<const uint8_t*> still;           // expert: the buffer it is on its way from, nullptr: none
        std::vector<int> changed;                    // experts whose entry changed since the GPU's table was made
        std::vector<std::vector<int>> open, spare;   // the free entries of each size: pinned, ordinary
        size_t n_open = 0;                           // (the pinned ones)
        std::vector<int> leaving, leaving2;          // by size: the entries free once their expert has arrived elsewhere
        int shut = 0;                                // the pinned entries store_shrink took
        std::vector<int> rest;                       // experts picked so far that aren't here, the most picked last
        unsigned rest_at = 0;                        // the step they were listed at
        std::vector<int> hand, hand2;                // by size: the entry the next look for a victim starts from
        int coming = 0;
        // x goes to `entry`, from adm_h's buffer buf, from entry `from`, or from the file (both -1)
        // (slot: `incoming` has the bytes the file would give, held for the job)
        // (lend: entry's own bytes stay, and its pages go to the system)
        struct Job { int entry, x, buf = -1, from = -1, slot = -1; bool lend = false; };
        std::vector<Job> next, landed;               // to be handed to the threads; done by them
        std::vector<uint8_t> flying;                 // by entry: the jobs handed to them that read or write it
        std::vector<Job> filled;                     // read by store_fill's threads (m)
        int filling = 0;                             // the experts it has still to bring
        std::vector<int> due;                        // expert: the entry it brings it to
        std::unique_ptr<std::atomic<char>[]> take;   // expert: 1 its read is still nobody's; who sets it to 0 brings it
        std::vector<int> wanted;                     // experts a prompt read from the file meanwhile
        double asks = 0.0;                           // the experts a step read from the file, over the last few steps
        std::atomic<bool> hold{false};               // a prompt is being read: the disk is its own
        std::atomic<bool> writing{false};            // an answer is being written: most of the disk is its lane's
        // the memory, a piece at a time: its entries, the step it was closed at (nothing new goes there), and freed
        struct Piece { void* p; int first, n; bool pinned; size_t bytes; unsigned closed = 0; bool gone = false; };
        std::vector<Piece> pieces;
        std::vector<std::pair<uint8_t*, void*>> ahead;   // pieces pinned while the weights load (store_ahead), as store_pinned gives them
        std::thread aheads;
        double least = 1.5, leave = 3.0;             // NEMO_LINK_FREE; what is left to the other programs at first (GB)
        nemo::RamWatch watch;                        // what is free, and how fast it goes
        int calm = 0;                                // the seconds in a row a piece given back would fit again
        double calm_at = 0;                          // the last one counted
        std::deque<Job> q;
        std::mutex m;
        std::condition_variable cv;
        strata::moe::FileReads rd;
        std::vector<uint32_t> n;                     // by expert, how often it was picked (PICK for each): slower to forget than the cache's (freq)
        uint64_t n_sum = 0;
        // by expert, its picks, each worth half as much every STORE_HALF tokens: the newest ones are worth `now`, which grows
        // instead of all the others going down
        bool recent = false;
        std::vector<float> hot;
        float now = 1.0f;
        int pass = 1;                                // (the tokens of the pass at hand)
        // the ordinary RAM's entries, from cap on: whose pages they are
        bool lend = false;
        std::unique_ptr<std::atomic<char>[]> lent;
        int lent_at = 0;                             // (the entry store_lend looks at next)
        std::atomic<long> woken{0}, lost{0}, wake_ns{0};
        long swapped = 0, kept = 0, more_n = 0;
        long brought_n = 0, asked_n = 0, idle_n = 0, late_n = 0, taken_in = 0;   // (the report's)
    } store;
    static constexpr int STORE_THREADS = 2, STORE_JOBS = 64, STORE_FILL = 3;
    static constexpr int STORE_FREE = 3;        // (the entries of each size kept free, of the pinned RAM and of the ordinary)
    static constexpr int STORE_KEEP = 4;        // (the pieces of 1 GB store_shrink leaves, and the fewest worth taking)
    static constexpr int STORE_CALM = 10;       // (the seconds other programs left the RAM alone before it is taken again)
    static constexpr uint8_t NO_PLACE = 0xff;   // (the size of an entry whose piece is closed)
    static constexpr float STORE_HALF = 128.0f, STORE_LONG = 1000.0f;   // (store_worth's)
    enum : char { OURS, LENT, MOVING, LOST };   // an entry's pages: here; the system's; on their way there or back; here again, the bytes gone

    int store_entry(const Layer& l, int e) const {
        if (!store.on) return -1;
        const int m = tok.nth[&l - L.data()];
        return m < 0 ? -1 : store.of[(size_t) m * n_expert + e];
    }
    // the same for one that isn't on its way to another
    int store_settled(const Layer& l, int e) const {
        const int entry = store_entry(l, e);
        return entry >= 0 && store.state[(size_t) tok.nth[&l - L.data()] * n_expert + e] == 2 ? entry : -1;
    }
    // where expert e of the layer is in the pinned RAM, nullptr: not there
    const uint8_t* store_has(const Layer& l, int e) const {
        const int entry = store_entry(l, e);
        return entry < 0 || entry >= store.cap ? nullptr : store.at[entry];
    }
    // the same place as the GPU addresses it
    const uint8_t* store_gpu(const Layer& l, int e) const {
        const int entry = store_entry(l, e);
        return entry < 0 || entry >= store.cap ? nullptr : store.gpu_at[entry];
    }
    // or in the ordinary one, for the CPU to read
    const uint8_t* in_ram(const Layer& l, int e) const {
        const int entry = store_entry(l, e);
        return entry < 0 ? nullptr : store_read(entry);
    }
    // whether it is in either: nobody is about to read it
    bool ram_has(const Layer& l, int e) const {
        const int entry = store_entry(l, e);
        return entry >= 0 && !store_gone(entry);
    }
    bool store_gone(int entry) const { return entry >= store.cap && store.lend && store.lent[entry].load(std::memory_order_acquire) == LOST; }
    // an entry's bytes, its pages taken back from the system if it had them; nullptr: another program wanted them.  By any
    // thread
    const uint8_t* store_read(int entry) const {
        if (entry < store.cap || !store.lend) return store.at[entry];
        auto& whose = store.lent[entry];
        for (;;) {
            char was = whose.load(std::memory_order_acquire);
            if (was == OURS) return store.at[entry];
            if (was == LOST) return nullptr;
            if (was == MOVING || !whose.compare_exchange_weak(was, MOVING, std::memory_order_acq_rel)) {
                g4cpu::pause();
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const bool there = strata::moe::LentRam::back(store.at[entry], sizes.bytes[store.was[entry]]);
            whose.store(there ? OURS : LOST, std::memory_order_release);
            auto& s = const_cast<ExpertStore&>(store);
            ++(there ? s.woken : s.lost);
            s.wake_ns += (long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    // the same to write there, whatever it held
    uint8_t* store_write(int entry) {
        store_read(entry);
        if (entry >= store.cap && store.lend) store.lent[entry].store(OURS, std::memory_order_release);
        return store.at[entry];
    }
    // an entry nobody reads or writes, to the system (by the thread that wrote it, or one the host told to)
    void store_lent(int entry) {
        if (entry < store.cap || !store.lend) return;
        const bool gone = strata::moe::LentRam::lend(store.at[entry], sizes.bytes[store.was[entry]]);
        store.lent[entry].store(gone ? LENT : OURS, std::memory_order_release);
    }
    // those of a few ordinary entries whose pages are ours, as a lane or a prompt read them, back to the system
    void store_lend() {
        if (!store.lend) return;
        std::vector<ExpertStore::Job> jobs;
        for (int k = std::min(store.more, 128); k > 0 && jobs.size() < 8; --k) {
            store.lent_at = (store.lent_at + 1) % store.more;
            const int entry = store.cap + store.lent_at, x = store.key[entry];
            if (store.cls[entry] == NO_PLACE || store.flying[entry] != 0 || x < 0 || store.of[x] != entry || store.state[x] != 2) continue;
            char ours = OURS;
            if (store.lent[entry].compare_exchange_strong(ours, MOVING, std::memory_order_acq_rel)) jobs.push_back({entry, x, -1, -1, -1, true});
        }
        store_send(jobs);   // (now: who wants to read one waits for it to have gone)
    }
    void store_send(const std::vector<ExpertStore::Job>& jobs) {
        if (jobs.empty()) return;
        store.coming += (int) jobs.size();
        for (const auto& j : jobs) store_flies(j, 1);
        {
            std::lock_guard<std::mutex> lk(store.m);
            store.q.insert(store.q.end(), jobs.begin(), jobs.end());
        }
        store.cv.notify_all();
    }
    // or on its way from the VRAM, in the buffer it goes through: a copy of some 0.1 ms the host may have to wait for, where
    // the file takes 0.9.  nullptr: it isn't
    const uint8_t* store_on_way(int x) const {
        if (store.still[x]) return store.still[x];
        for (const auto& j : adm_jobs) {
            if (j->old != x) continue;
            while (j->state.load(std::memory_order_acquire) == 0) g4cpu::pause();
            while (cudaEventQuery(j->done) == cudaErrorNotReady) g4cpu::pause();
            return adm_h + (size_t) j->buf * slot_bytes;
        }
        return nullptr;
    }
    uint32_t store_picks(int x) const { return store.n[x]; }
    // how much expert x deserves its place: its picks, or the late ones above all.  One that wasn't picked for a thousand
    // tokens is worth what it was before them, a thousandth of its picks
    double store_worth(int x) const {
        return store.recent ? (double) store.hot[x] + (double) store.n[x] / PICK * (double) store.now / STORE_LONG : (double) store.n[x];
    }
    // the worth a victim must stay under for x to take its place.  (By the picks alone, half as many at most: x is in RAM by
    // now, in `incoming` or the system's file cache if not here, where the lane reads it almost as fast)
    double store_over(int x) const { return store.recent ? store_worth(x) / 1.1 : (double) (store.n[x] / 2); }
    size_t store_bytes(int x) const { return L[tok.moe[x / n_expert]].up_bytes + L[tok.moe[x / n_expert]].dn_bytes; }
    void store_picked(int li, int e, uint32_t w) {
        if (!store.on || tok.nth[li] < 0) return;
        store.n[(size_t) tok.nth[li] * n_expert + e] += w;
        store.n_sum += w;
        if (store.recent) store.hot[(size_t) tok.nth[li] * n_expert + e] += store.now * std::min(1.0f, 64.0f / store.pass) * ((float) w / PICK);
    }
    // a pass of T tokens begins: the picks before it are as many tokens older as the last one had.  (A prompt's is worth 64
    // written tokens, however long: its picks would outlast the answer's)
    void store_age(int T) {
        const int before = std::exchange(store.pass, T);
        if (!store.recent) return;
        store.now *= std::exp2(std::min(before, 64) / STORE_HALF);
        if (store.now < 1e12f) return;
        for (float& h : store.hot) h /= store.now;
        store.now = 1.0f;
    }
    // (as of the last step, but for those a prompt took out since)
    bool store_cached(int x) const {
        const int sl = tok.where[x];
        return sl >= 0 && slot_key[sl] == (tok.moe[x / n_expert] << 16 | x % n_expert);
    }
    // an entry for an expert of size cls, pinned or in ordinary RAM: a free one, else store_victim's; -1: none
    int store_place(int cls, double least, bool pinned = true) {
        auto& open = (pinned ? store.open : store.spare)[cls];
        if (open.empty()) return store_victim(cls, least, pinned);
        const int entry = open.back();
        open.pop_back();
        store.n_open -= pinned;
        return entry;
    }
    void store_free(int entry) {
        if (store.cls[entry] == NO_PLACE) return;
        store.key[entry] = -1;
        const bool pinned = entry < store.cap;
        (pinned ? store.open : store.spare)[store.cls[entry]].push_back(entry);
        store.n_open += pinned;
    }
    // that of the expert worth least of a few of size cls, in turn, or of one the cache holds too; -1 where each of them is
    // worth `least` or more
    int store_victim(int cls, double least, bool pinned) {
        int entry = -1;
        const int first = pinned ? 0 : store.cap, n = pinned ? store.cap : store.more;
        int& turn = (pinned ? store.hand : store.hand2)[cls];
        for (int i = 0, looked = 0; i < n && looked < 48; ++i) {
            turn = (turn + 1) % n;
            const int c = first + turn;
            if (store.cls[c] != cls) continue;
            ++looked;
            const int old = store.key[c];
            if (old < 0 || store.of[old] != c || store.state[old] == 1) continue;   // (free, or its expert on its way)
            const double worth = store_cached(old) ? 0.0 : store_worth(old) + (store.recent ? 0 : PICK);
            if (worth >= least) continue;
            if (std::any_of(adm_jobs.begin(), adm_jobs.end(), [&](const auto& j) { return j->from == store.at[c]; })) continue;
            least = worth;
            entry = c;
        }
        return entry;
    }
    void store_landed(int x, int entry) {
        if (store.cls[entry] == NO_PLACE) {   // (closed on its way: nowhere)
            store.state[x] = 0;
            return;
        }
        store.of[x] = entry;
        store.state[x] = 2;
        store.changed.push_back(x);
    }
    void store_leaves(int x) {
        store.of[x] = -1;
        store.state[x] = 0;
        store.changed.push_back(x);
    }
    // the entry is x's from now on, its bytes on their way
    void store_give(int entry, int x) {
        if (const int old = store.key[entry]; old >= 0 && store.of[old] == entry) store_leaves(old);
        store.key[entry] = x;
        store.state[x] = 1;
    }
    // expert x to a free entry, from the one it is in if any: that one is free once x has arrived
    void store_move(int entry, int x) {
        const int from = store.of[x];
        if (from >= 0) ++(from < store.cap ? store.leaving : store.leaving2)[store.cls[from]];
        store.key[entry] = x;
        store.state[x] = 1;
        store.next.push_back({entry, x, -1, from, from >= 0 ? -1 : incoming_held(x)});
    }
    // the pinned expert of an entry to the ordinary RAM, in the place of one picked less, or nowhere
    void store_demote(int entry) {
        const int old = store.key[entry], to = store_cached(old) ? -1 : store_place(store.cls[entry], store_worth(old), false);
        if (to < 0) {
            store_leaves(old);
            store_free(entry);
            return;
        }
        if (const int gone = store.key[to]; gone >= 0 && store.of[gone] == to) store_leaves(gone);
        store_move(to, old);
    }
    // the free entries that experts on their way took, free again
    void store_make_room() {
        for (size_t c = 0; c < store.open.size(); ++c) {
            while ((int) store.open[c].size() + store.leaving[c] < STORE_FREE && (int) store.next.size() < STORE_JOBS) {
                const int entry = store_victim((int) c, INFINITY, true);
                if (entry < 0) break;
                store_demote(entry);
            }
            while ((int) store.spare[c].size() + store.leaving2[c] < STORE_FREE) {
                const int entry = store_victim((int) c, INFINITY, false);
                if (entry < 0) break;
                store_leaves(store.key[entry]);
                store_free(entry);
            }
        }
    }
    // the cache's expert `key`, by its number here; -1: none, or here (or coming) already
    int store_lacks(int key) const {
        if (key < 0 || tok.nth[key >> 16] < 0) return -1;
        const int x = tok.nth[key >> 16] * n_expert + (key & 0xFFFF);
        return store.state[x] == 0 ? x : -1;
    }
    // Expert e of layer li is about to be copied to the slot of the cache's `key`, which goes where e is here, or in the
    // place of one picked less if e comes from the file: it would be on the disk alone.  -1: it doesn't
    int store_swap(int li, int e, int key, int& entry) {
        const int x = store.on ? store_lacks(key) : -1;
        if (x < 0) return -1;
        entry = store_settled(L[li], e);
        if (entry >= 0) {
            store.state[x] = 1;
            return x;
        }
        entry = store_place(L[key >> 16].cls, store_worth(x));
        if (entry < 0) return -1;
        store_give(entry, x);
        return x;
    }
    // and is there, `old` in buffer buf
    void store_swapped(int entry, int old, int buf) {
        if (store.cls[entry] == NO_PLACE) {
            store.state[old] = 0;
            adm_buf_busy[buf] = 0;
            return;
        }
        if (store.key[entry] != old) store_give(entry, old);
        store.still[old] = adm_h + (size_t) buf * slot_bytes;
        store.next.push_back({entry, old, buf});
        ++store.swapped;
    }
    // A prompt's pass writes over slot sl: its expert goes to the pinned RAM first, in the place of expert e of layer li, the
    // slot's next one, or (li -1: nothing else reads these entries) of one picked less.  On s; the host waits for it before it
    // looks for an expert again.  later: the copy is left to the caller, from and to as nemo::fetch takes them
    struct Later { std::vector<const void*> from; std::vector<void*> to; std::vector<size_t> bytes; };
    void store_keep(int sl, int li = -1, int e = -1, Later* later = nullptr) {
        if (!store.on) return;
        const int x = store_lacks(slot_key[sl]);
        if (x < 0) return;
        int entry = li < 0 ? -1 : store_settled(L[li], e);
        if (li < 0 || (entry < 0 && store_entry(L[li], e) >= 0)) entry = store_place(L[slot_key[sl] >> 16].cls, store_worth(x));
        if (entry < 0 || entry >= store.cap) return;
        store_give(entry, x);
        if (later) {
            // (an entry given twice: the first one's expert is out of it already)
            const size_t i = (size_t) (std::find(later->to.begin(), later->to.end(), store.gpu_at[entry]) - later->to.begin());
            if (i == later->to.size()) {
                later->from.push_back(nullptr);
                later->to.push_back(const_cast<uint8_t*>(store.gpu_at[entry]));
                later->bytes.push_back(0);
            }
            later->from[i] = slot_ptr(sl);
            later->bytes[i] = sizes.bytes[store.cls[entry]];   // (the place's and the slot's: whole 256s)
        } else {
            CK(cudaMemcpyAsync(store.at[entry], slot_ptr(sl), store_bytes(x), cudaMemcpyDeviceToHost, s));
        }
        store_landed(x, entry);
        ++store.kept;
    }
    // those copies on s, by a kernel: pieces of the same size a launch
    void copy_later(Later& c) {
        for (size_t i = 0; i < c.from.size();) {
            size_t n = 1;
            while (n < (size_t) nemo::FETCH_SET && i + n < c.from.size() && c.bytes[i + n] == c.bytes[i]) ++n;
            nemo::fetch(&c.from[i], &c.to[i], (int) n, c.bytes[i], store.blocks, store.deep, s);
            i += n;
        }
        send(s);
        c = Later{};
    }

    // the RAM other programs could take now, and be promised
    static double store_free_gb() { return std::min(g4cpu::free_ram_bytes(), g4cpu::free_commit_bytes()) / 1073741824.0; }

    // `bytes` of RAM the GPU reads itself, nullptr: none; q: as the GPU addresses them.  Its pages touched by a few threads and
    // then handed to the driver: 14 GB in 0.5 s on the laptop where cudaHostAlloc, which does it all on one, takes 2.3 and
    // keeps every other CUDA call waiting
    static uint8_t* store_pinned(size_t bytes, void*& q) {
        auto* p = (uint8_t*) ::operator new(bytes, std::align_val_t(4096), std::nothrow);
        if (!p) return nullptr;
        constexpr int nt = 8;
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                for (size_t o = bytes / 4096 * t / nt * 4096, end = bytes / 4096 * (t + 1) / nt * 4096; o < end; o += 4096)
                    *(volatile uint8_t*) (p + o) = 0;
            });
        for (auto& t : th) t.join();
        if (cudaHostRegister(p, bytes, cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            ::operator delete(p, std::align_val_t(4096));
            return nullptr;
        }
        CK(cudaHostGetDevicePointer(&q, p, 0));
        return p;
    }

    static double store_left_gb(double ram) { return std::max(3.0, ram / 6); }   // (to the other programs at first)
    // most of the RAM store_init will want, pinned by a thread of its own while the weights are read: what surely doesn't fit
    // in the VRAM, and 2 GB less than the other limits allow, as the checkpoints aren't counted yet
    void store_ahead() {
        const char* v = std::getenv("NEMO_LINK");
        if (!step_on || (v && std::strcmp(v, "0") == 0) || std::getenv("NEMO_LINK_GB")) return;
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        double bytes = -(double) fr;
        for (const auto& t : g->tensors())
            if (t.name.find("_exps.") != std::string::npos) bytes += (double) strata::ggml_row_bytes(t.type, t.shape[0]) * t.elements() / t.shape[0];
        const double ram = g4cpu::ram_bytes() / 1073741824.0;
        const int n = (int) std::min(bytes / 1073741824.0, std::min(store_free_gb() - store_left_gb(ram), ram / 2 - 1.5) - 2.0);
        if (n < STORE_KEEP) return;
        store.aheads = std::thread([this, n] {
            for (int i = 0; i < n; ++i) {
                void* q = nullptr;
                uint8_t* p = store_pinned((size_t) 1 << 30, q);
                if (!p) return;
                store.ahead.emplace_back(p, q);
            }
        });
    }
    // what store_init didn't take of it
    void store_unpin() {
        for (const auto& [p, q] : store.ahead) {
            CK(cudaHostUnregister(p));
            ::operator delete(p, std::align_val_t(4096));
        }
        store.ahead.clear();
    }

    void store_init() {
        const char* v = std::getenv("NEMO_LINK");
        if (!v || !*v) v = "auto";
        if (std::strcmp(v, "0") == 0) return;
        if (store.aheads.joinable()) store.aheads.join();
        // (what loading the model left of the file in this process, some 3 GB: the system's again, and so free)
        for (const auto& t : g->tensors())
            if (t.name.find("_exps.") == std::string::npos && t.name.find("token_embd") == std::string::npos)
                g4cpu::drop_mapped(g->tensor_data(t), strata::ggml_row_bytes(t.type, t.shape[0]) * t.elements() / t.shape[0]);
        store.adapt = std::strcmp(v, "auto") == 0;
        for (auto& share : store.share) share.assign(tok.moe.size(), store.adapt ? 0.4 : std::max(1, std::min(100, std::atoi(v))) / 100.0);
        store.waited.assign(tok.moe.size(), 0);
        const double ram = g4cpu::ram_bytes() / 1073741824.0;
        if (const char* f = std::getenv("NEMO_LINK_FREE")) store.least = std::atof(f);
        const char* asked = std::getenv("NEMO_LINK_GB");
        store.leave = asked ? store.least + 0.25 : store_left_gb(ram);
        const double later = ckpt_bytes() / 1073741824.0, leave = store.leave + later;   // (the checkpoints are still to come)
        // (those the cache won't hold, and a few: it takes the VRAM that is free now, but for some buffers)
        size_t fr = 0, tot = 0, bytes = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (int i : tok.moe) bytes += (L[i].up_bytes + L[i].dn_bytes) * n_expert;
        const double cached = std::min(1.0, (double) (fr - std::min(fr, (size_t) 1 << 30)) / bytes);
        const double gb = asked ? std::max(0.0, std::atof(asked)) : cached == 1.0 ? 0.0 : (1.0 - cached) * bytes / 1073741824.0 + 1.0;
        // (Windows lets the GPU have half of the RAM: past it the driver's own allocations fail)
        const double left = std::min(store_free_gb() + (double) store.ahead.size() - leave, ram / 2 - 1.5);
        if (!asked && (gb <= 0 || left < std::min(gb, (double) STORE_KEEP))) {
            store_unpin();
            if (gb > 0) std::fprintf(stderr, "nemochonk: %.1f GB of RAM free, too little to keep experts in it\n", store_free_gb());
            return;
        }
        // (whether some of the experts will be in the file alone.  What is lent is still free to the other programs, and what
        // the file cache would hold for the lane isn't needed: a little more than what sends it back is left of either)
        const double need = (1.0 - cached) * bytes / 1073741824.0;
        store.recent = env_on("NEMO_LINK_RECENT", need > (asked ? gb : store_free_gb() + (double) store.ahead.size() - leave));
        store.lend = env_on("NEMO_LINK_LEND", store.recent && strata::moe::LentRam::can());
        const double plain = asked || !store.recent ? leave : later + store.least + (store.lend ? 0.5 : 1.0);
        const size_t chunk = (size_t) 1 << 30, all = tok.moe.size() * n_expert;
        const double t0 = now_s();
        std::vector<const uint8_t*>& as_gpu = store.gpu_at;
        int chunks = 0;
        for (; chunks + 1 <= std::min(gb, left) && store.at.size() < all; ++chunks) {
            void* q = nullptr;
            uint8_t* p = nullptr;
            if (store.ahead.empty()) {
                p = store_pinned(chunk, q);
            } else {
                std::tie(p, q) = store.ahead.back();
                store.ahead.pop_back();
            }
            if (!p) break;
            const nemo::Places in = nemo::deal_places(sizes, chunk, all - store.at.size());
            store.pieces.push_back({p, (int) store.at.size(), in.n(), true, chunk});
            for (int i = 0; i < in.n(); ++i) {
                store.at.push_back(p + in.at[i]);
                as_gpu.push_back((const uint8_t*) q + in.at[i]);
                store.cls.push_back(in.cls[i]);
            }
        }
        store_unpin();
        store.cap = (int) store.at.size();
        if (store.cap == 0) {
            std::fprintf(stderr, "nemochonk: no RAM to pin for the experts (%.1f GB free)\n", store_free_gb());
            return;
        }
        CK(cudaMalloc(&store.d_at, as_gpu.size() * sizeof(as_gpu[0])));
        CK(cudaMemcpy(store.d_at, as_gpu.data(), as_gpu.size() * sizeof(as_gpu[0]), cudaMemcpyHostToDevice));
        const size_t np = (size_t) GRAPH_T * nemo::TOK_OWN;
        CK(cudaMalloc(&store.room, np * slot_bytes));
        CK(cudaMalloc(&store.from, np * sizeof(void*)));
        CK(cudaStreamCreateWithFlags(&store.s, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&store.picked, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&store.brought, cudaEventDisableTiming));
        store_more(std::min(gb - chunks, store_free_gb() - plain), all);
        store.of.assign(all, -1);
        store.state.assign(all, 0);
        store.n.assign(all, 0);
        if (store.recent) store.hot.assign(all, 0.0f);
        if (store.lend) store.lent = std::make_unique<std::atomic<char>[]>(store.at.size());
        store.key.assign(store.at.size(), -1);
        store.flying.assign(store.at.size(), 0);
        store.open.resize(sizes.bytes.size());
        store.spare.resize(sizes.bytes.size());
        store.hand.assign(sizes.bytes.size(), 0);
        store.hand2.assign(sizes.bytes.size(), 0);
        store.leaving.assign(sizes.bytes.size(), 0);
        store.leaving2.assign(sizes.bytes.size(), 0);
        store.still.assign(all, nullptr);
        store.was = store.cls;
        for (int i = (int) store.at.size(); i-- > 0;) (i < store.cap ? store.open : store.spare)[store.cls[i]].push_back(i);
        store.n_open = store.cap;
        store.rd.open(exp_files, STORE_THREADS);
        for (int t = 0; t < STORE_THREADS; ++t)
            std::thread([this, t] {
                if (store.lend) strata::moe::LentRam::reads_go_first();
                for (;;) {
                    ExpertStore::Job j;
                    {
                        std::unique_lock<std::mutex> lk(store.m);
                        store.cv.wait(lk, [&] { return !store.q.empty(); });
                        j = store.q.front();
                        store.q.pop_front();
                    }
                    uint8_t* at = j.lend ? nullptr : store_write(j.entry);
                    const uint8_t* from = j.from >= 0 ? store_read(j.from) : nullptr;
                    if (j.lend) {}
                    else if (j.buf >= 0) std::memcpy(at, adm_h + (size_t) j.buf * slot_bytes, store_bytes(j.x));
                    else if (from) std::memcpy(at, from, store_bytes(j.x));
                    else if (!incoming_copy(j.slot, L[tok.moe[j.x / n_expert]], at)) read_expert(store.rd, t, L[tok.moe[j.x / n_expert]], j.x % n_expert, at);
                    if (j.slot >= 0) incoming.hold(j.slot, -1);
                    store_lent(j.entry);
                    std::lock_guard<std::mutex> lk(store.m);
                    store.landed.push_back(j);
                }
            }).detach();
        mapped(store.late, store.d_late, tok.moe.size() * FLAG);
        CK(cudaMalloc(&store.mixed, tok.moe.size() * FLAG * sizeof(unsigned)));
        CK(cudaMemset(store.mixed, 0, tok.moe.size() * FLAG * sizeof(unsigned)));
        const double rate = store_blocks(as_gpu[0], chunk);
        store.on = true;
        std::fprintf(stderr, "nemochonk: RAM pinned for up to %d experts the GPU reads itself (%.1f GB/s, %d blocks, %d reads at a time), "
                     "and %d more in ordinary RAM%s, %.1f s%s\n", store.cap, rate, store.blocks, store.deep, store.more,
                     store.lend ? " lent to the system" : "", now_s() - t0, store.recent ? "; those picked lately stay" : "");
    }
    static constexpr size_t STORE_PLAIN = (size_t) 256 << 20;   // (a piece of ordinary RAM)
    uint8_t* store_plain() const {   // (+ 64: the lane's loads may end past a row)
        if (store.lend) return strata::moe::LentRam::take(STORE_PLAIN + 64);
        return (uint8_t*) ::operator new(STORE_PLAIN + 64, std::align_val_t(4096), std::nothrow);
    }
    // up to gb of ordinary RAM too
    void store_more(double gb, size_t all) {
        for (; gb >= 0.25 && store.at.size() < all; gb -= 0.25) {
            auto* p = store_plain();
            if (!p) break;
            const nemo::Places in = nemo::deal_places(sizes, STORE_PLAIN, all - store.at.size());
            store.pieces.push_back({p, (int) store.at.size(), in.n(), false, STORE_PLAIN});
            for (int i = 0; i < in.n(); ++i) {
                store.at.push_back(p + in.at[i]);
                store.cls.push_back(in.cls[i]);
            }
        }
        store.more = (int) store.at.size() - store.cap;
    }
    void store_fetch(int blocks, int deep, int T, size_t bytes, const unsigned* done, volatile unsigned* late, cudaStream_t on) {
        const auto kernel = deep == 2 ? nemo::k_tok_fetch<2> : deep == 4 ? nemo::k_tok_fetch<4> : nemo::k_tok_fetch<8>;
        kernel<<<dim3(blocks, T), 1024, 0, on>>>(store.from, store.room, slot_bytes, bytes, tok.row, done, late);
    }
    // the fewest blocks k_tok_fetch reads the pinned RAM with as fast as with more; how fast, in GB/s
    double store_blocks(const uint8_t* ram, size_t n) {
        std::vector<const uint8_t*> from((size_t) GRAPH_T * nemo::TOK_OWN);
        for (int i = 0; i < nemo::TOK_OWN; ++i) from[i] = ram + std::min((size_t) i * slot_bytes, n - slot_bytes);
        CK(cudaMemcpy(store.from, from.data(), from.size() * sizeof(void*), cudaMemcpyHostToDevice));
        const double gb = (double) nemo::TOK_OWN * slot_bytes / 1e9;
        const auto rate = [&](int blocks, int deep) {
            const double t0 = now_s();
            store_fetch(blocks, deep, 1, slot_bytes, nullptr, nullptr, s);
            CK(cudaStreamSynchronize(s));
            return gb / (now_s() - t0);
        };
        for (const double t0 = now_s(); now_s() - t0 < 0.05;) rate(8, 2);   // (an idle link goes up to its speed first)
        struct { int blocks, deep; double rate; } tried[] = {{1, 2}, {1, 4}, {1, 8}, {2, 2}, {2, 4}, {2, 8}, {3, 2}, {3, 4}, {3, 8}, {6, 2}, {6, 4}, {12, 2}};
        for (int rep = 0; rep < 5; ++rep)
            for (auto& t : tried) t.rate = std::max(rep ? t.rate : 0.0, rate(t.blocks, t.deep));
        double best = 0.0;
        for (const auto& t : tried) best = std::max(best, t.rate);
        const auto& pick = *std::find_if(std::begin(tried), std::end(tried), [&](const auto& t) { return t.rate >= 0.97 * best; });
        store.blocks = pick.blocks;
        store.deep = pick.deep;
        if (env_on("NEMO_PROFILE", false))
            for (const auto& t : tried)
                std::fprintf(stderr, "nemochonk: %d blocks read the pinned RAM %d at a time: %.1f GB/s\n", t.blocks, t.deep, t.rate);
        return pick.rate;
    }

    // as the model starts: every entry filled, with the experts picked most that the cache doesn't hold (all the layers in
    // turn where nothing is known), the most picked first.  With --serve behind the first requests' back: until an expert is
    // here (store_filled) it comes from the file.  How many
    bool serving = false;
    int store_fill() {
        if (!store.on) return 0;
        if (!seen.empty())   // (what NEMO_PICKS knows, worth 1024 tokens)
            for (size_t m = 0; m < tok.moe.size(); ++m) {
                uint32_t* n = store.n.data() + m * n_expert;
                nemo::known_picks(seen.data() + (size_t) tok.moe[m] * n_expert, n_expert, 1024 * n_used, PICK, n);
                store.n_sum += std::accumulate(n, n + n_expert, (uint64_t) 0);
            }
        std::vector<int> want, rest;
        for (int e = 0; e < n_expert; ++e)
            for (int m = 0; m < (int) tok.moe.size(); ++m)
                if (slot_of.find(tok.moe[m] << 16 | e) == slot_of.end()) want.push_back(m * n_expert + e);
        std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return store_picks(a) > store_picks(b); });
        std::vector<ExpertStore::Job> jobs;
        for (int x : want) {
            const int cls = L[tok.moe[x / n_expert]].cls;
            const bool pinned = (int) store.open[cls].size() > STORE_FREE;
            auto& open = (pinned ? store.open : store.spare)[cls];
            if ((int) open.size() <= STORE_FREE) {
                rest.push_back(x);
                continue;
            }
            jobs.push_back({open.back(), x});
            open.pop_back();
            store.n_open -= pinned;
            store.key[jobs.back().entry] = x;
            store.state[x] = 1;
            store_flies(jobs.back(), 1);
        }
        const int n = store.filling = (int) jobs.size();
        store.due.assign(store.of.size(), -1);
        store.take = std::make_unique<std::atomic<char>[]>(store.of.size());
        for (const auto& j : jobs) store.due[j.x] = j.entry, store.take[j.x] = 1;
        store.asks = 100.0;
        // (the others as many as fit, 1 GB aside and what the ordinary RAM above will take, the most picked)
        const double room = (double) g4cpu::free_ram_bytes() - 1073741824.0 - (double) store.more * slot_bytes;
        rest.resize(std::min(rest.size(), (size_t) std::max(0.0, room / slot_bytes)));
        std::sort(rest.begin(), rest.end());
        const auto fill = [this, spans = store_spans(std::move(jobs)), n] {
            const double t0 = now_s();
            store_read(spans.size(), STORE_FILL, true, [&](strata::moe::FileReads& rd, int t, size_t i, uint8_t*) {
                store_span(rd, t, spans[i]);
            }, [this](int t) { return store.hold.load(std::memory_order_relaxed) || (t > 0 && store.writing.load(std::memory_order_relaxed)); });
            std::fprintf(stderr, "nemochonk: %d experts read into the RAM kept for them, %.1f s\n", n, now_s() - t0);
        };
        // the experts that are nowhere here, read once: the system keeps them in the RAM nobody uses, where the lane finds them
        // without the disk
        const auto warm = [this, rest = std::move(rest)] {
            if (rest.empty() || store.lend) return;   // (they would take the place of what is lent)
            const double t0 = now_s();
            store_read(rest.size(), 4, false, [&](strata::moe::FileReads& rd, int t, size_t i, uint8_t* b) {
                read_expert(rd, t, L[tok.moe[rest[i] / n_expert]], rest[i] % n_expert, b);
            });
            std::fprintf(stderr, "nemochonk: the other %zu experts read into the system's file cache, %.1f s\n", rest.size(), now_s() - t0);
        };
        if (serving) {
            std::thread([fill, warm] { fill(); warm(); }).detach();
            return n;
        }
        fill();
        store_filled();
        std::thread(warm).detach();
        return n;
    }
    // The experts to read, a few that are next to each other in the file at a time: an SSD's speed goes by a read's size (on
    // the laptop 2.1 GB/s at 832 KB, 4.4 at 4 MB, however many are asked for at once).  Those picked most first
    static constexpr size_t SPAN = (size_t) 16 << 20;
    static constexpr int SPAN_GAP = 2;   // (experts nobody asked for read along with the others)
    std::vector<std::vector<ExpertStore::Job>> store_spans(std::vector<ExpertStore::Job> jobs) const {
        std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
        std::vector<std::vector<ExpertStore::Job>> spans;
        for (const auto& j : jobs) {
            const auto* v = spans.empty() ? nullptr : &spans.back();
            if (!v || v->front().x / n_expert != j.x / n_expert || j.x - v->back().x > SPAN_GAP + 1 ||
                (j.x - v->front().x + 1) * store_bytes(j.x) > SPAN)
                spans.emplace_back();
            spans.back().push_back(j);
        }
        std::vector<std::pair<double, size_t>> order;
        for (size_t i = 0; i < spans.size(); ++i) {
            double picks = 0;
            for (const auto& j : spans[i]) picks += store_picks(j.x);
            order.emplace_back(-picks / spans[i].size(), i);
        }
        std::sort(order.begin(), order.end());
        std::vector<std::vector<ExpertStore::Job>> out;
        for (const auto& [_, i] : order) out.push_back(std::move(spans[i]));
        return out;
    }
    // (while an answer is written one thread reads a little at a time: what its lane asks for waits behind it)
    static constexpr size_t SOFT = (size_t) 2 << 20;
    void store_span(strata::moe::FileReads& rd, int t, const std::vector<ExpertStore::Job>& all) {
        thread_local std::vector<uint8_t> b;
        std::vector<ExpertStore::Job> v;
        for (const auto& j : all)
            if (store.take[j.x].exchange(0)) v.push_back(j);
        if (v.empty()) return;
        const Layer& l = L[tok.moe[v[0].x / n_expert]];
        const int first = v.front().x % n_expert, n = v.back().x - v.front().x + 1;
        bool ok = l.exp_file >= 0;
        for (const auto& [from, bytes, to] : {std::tuple(l.up_foff, l.up_bytes, (size_t) 0), std::tuple(l.dn_foff, l.dn_bytes, l.up_bytes)}) {
            if (b.size() < n * bytes) b.resize(n * bytes);
            for (size_t at = 0, k; ok && at < n * bytes; at += k) {
                k = std::min(n * bytes - at, store.writing.load(std::memory_order_relaxed) ? SOFT : SPAN);
                ok = rd.read(t, l.exp_file, from + (uint64_t) first * bytes + at, b.data() + at, k);
            }
            for (const auto& j : v)
                if (ok) std::memcpy(store.at[j.entry] + to, b.data() + (size_t) (j.x - v.front().x) * bytes, bytes);
        }
        if (!ok)
            for (const auto& j : v) read_expert(rd, t, l, j.x % n_expert, store.at[j.entry]);
        for (const auto& j : v) store_lent(j.entry);
        std::lock_guard<std::mutex> lk(store.m);
        store.filled.insert(store.filled.end(), v.begin(), v.end());
    }
    // each of n reads by one of so many threads, with a buffer of its own; wait(t): thread t takes no other for now
    void store_read(size_t n, int threads, bool direct, const std::function<void(strata::moe::FileReads&, int, size_t, uint8_t*)>& one,
                    const std::function<bool(int)>& wait = nullptr) {
        strata::moe::FileReads rd;
        rd.open(exp_files, threads, direct);
        std::atomic<size_t> at{0};
        std::vector<std::thread> th;
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&, t] {
                std::vector<uint8_t> b(slot_bytes);
                for (;;) {
                    while (wait && at.load() < n && wait(t)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    const size_t i = at.fetch_add(1);
                    if (i >= n) return;
                    one(rd, t, i, b.data());
                }
            });
        for (auto& t : th) t.join();
    }
    // the experts store_fill has read since the last time, here now
    void store_filled() {
        if (store.filling == 0) return;
        std::vector<ExpertStore::Job> in;
        {
            std::lock_guard<std::mutex> lk(store.m);
            in.swap(store.filled);
        }
        for (const auto& j : in) {
            store_flies(j, -1);
            store_landed(j.x, j.entry);
        }
        store.filling -= (int) in.size();
    }
    // expert x, that a lane (or a short prompt) has just read from the file, to the place store_fill has for it, ahead of the others: it was read
    // again and again until its turn came, and the cache takes in only what is here
    void store_first(int x) {
        if (store.filling == 0 || !store.take[x].exchange(0)) return;
        const int entry = store.due[x];
        store_flies({entry, x}, -1);
        --store.filling;
        store.next.push_back({entry, x, -1, -1, incoming_held(x)});
    }
    // the experts whose bytes the threads have put where they go
    void store_arrived() {
        std::lock_guard<std::mutex> lk(store.m);
        for (const auto& j : store.landed) {
            store_flies(j, -1);
            if (j.lend) continue;
            const bool stays = store.of[j.x] >= 0 && store.cls[j.entry] == NO_PLACE;   // (closed on its way: where it was)
            const bool left = store.of[j.x] >= 0 && !stays;
            if (j.from >= 0) --(j.from < store.cap ? store.leaving : store.leaving2)[store.was[j.from]];
            if (stays) store.state[j.x] = 2;
            else store_landed(j.x, j.entry);
            if (left) store_free(j.from);
            if (j.buf >= 0) adm_buf_busy[j.buf] = 0, store.still[j.x] = nullptr;
            else ++store.taken_in;
        }
        store.coming -= (int) store.landed.size();
        store.landed.clear();
    }
    // once a step's last layer with experts is done, before its absent experts (tok.missed) are forgotten: the experts that
    // came in, and which ones to bring in next
    void store_step() {
        if (!store.on) return;
        store_filled();
        store_arrived();
        if (probe.on) store_check();
        if (tok.seq % 8 == 0) store_shrink();
        store.asks += 0.2 * ((double) (tok.from_file - std::exchange(tok.from_file_then, tok.from_file)) - store.asks);
        if (store.n_sum > 4096ull * PICK * n_used * tok.moe.size()) {   // (the older half as much every 4096 tokens or fewer)
            for (uint32_t& n : store.n) n /= 2;
            store.n_sum /= 2;
        }
        const auto room = [&] { return store.coming + (int) store.next.size() < STORE_JOBS; };
        const auto bring = [&](int x) {
            if (store.state[x] == 2 && store_gone(store.of[x])) {   // (another program has its RAM)
                const int entry = store.of[x];
                store_leaves(x);
                store_free(entry);
            }
            const int from = store.of[x], cls = L[tok.moe[x / n_expert]].cls;
            if (store.state[x] == 1 && from < 0) store_first(x);
            if (store.state[x] == 1 || (from >= 0 && from < store.cap)) return;
            // (the one it replaces goes to the ordinary RAM)
            auto& open = store.open[cls];
            const bool full = (int) open.size() <= STORE_FREE;
            const int out = full ? store_victim(cls, store_over(x), true) : -1;
            if (!open.empty() && (!full || out >= 0)) {
                const int entry = store_place(cls, 0);
                if (out >= 0) store_demote(out);
                store_move(entry, x);
            } else if (from < 0) {
                const int entry = store_place(cls, store_worth(x), false);
                if (entry < 0) return;
                store_give(entry, x);
                store_move(entry, x);
            }
        };
        for (const auto& [li, e] : tok.missed) {
            if (!room()) break;
            bring(tok.nth[li] * n_expert + e);
        }
        for (; !store.wanted.empty() && room(); store.wanted.pop_back())
            if (store.state[store.wanted.back()] == 1) store_first(store.wanted.back());
        store_lend();
        store_make_room();
        if (store.n_open <= STORE_FREE * store.open.size()) return;
        if (store.rest.empty() && (store.rest_at == 0 || tok.seq - store.rest_at > 64)) {   // (a prompt's picks, above all)
            for (int x = 0; x < (int) store.of.size(); ++x)
                if (store.state[x] == 0 && tok.where[x] < 0 && store_picks(x) > 0) store.rest.push_back(x);
            std::sort(store.rest.begin(), store.rest.end(), [&](int a, int b) { return store_picks(a) < store_picks(b); });
            store.rest_at = tok.seq + 1;
        }
        while (!store.rest.empty() && store.n_open > STORE_FREE * store.open.size() && room()) {
            bring(store.rest.back());
            store.rest.pop_back();
        }
    }
    // NEMO_LINK_CHECK=1: the entries agree with the experts, and 16 experts a step, in turn, have the file's bytes
    struct { bool on = env_on("NEMO_LINK_CHECK", false); size_t next = 0; long looked = 0, wrong = 0; } probe;
    void store_check() {
        const auto bad = [&](const char* what, int x) {
            if (++probe.wrong <= 20) std::fprintf(stderr, "nemochonk: NEMO_LINK_CHECK: step %u, expert %d: %s\n", tok.seq, x, what);
        };
        for (int x = 0; x < (int) store.of.size(); ++x) {
            const int entry = store.of[x];
            if (entry >= 0 && store.key[entry] != x) bad("its entry is another's", x);
            if (entry >= 0 && store.cls[entry] != L[tok.moe[x / n_expert]].cls) bad("in an entry of another size", x);
            if (store.state[x] == 2 ? entry < 0 : store.state[x] == 0 && entry >= 0) bad("its state isn't what its entry says", x);
        }
        for (const auto* list : {&store.open, &store.spare})
            for (const auto& v : *list)
                for (int i : v)
                    if (const int x = store.key[i]; x >= 0 && store.of[x] == i) bad("in a free entry", x);
        for (int k = 0; k < 16; ++k) {
            const int x = (int) (probe.next++ % store.of.size()), e = x % n_expert;
            const Layer& l = L[tok.moe[x / n_expert]];
            const uint8_t* p = store.of[x] >= 0 ? store_read(store.of[x]) : store.still[x];
            if (!p) continue;
            ++probe.looked;
            if (std::memcmp(p, l.host_up + (size_t) e * l.up_bytes, l.up_bytes) != 0 ||
                std::memcmp(p + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes) != 0)
                bad(store.of[x] >= 0 ? "not the file's bytes" : "not the file's bytes on its way", x);
            g4cpu::drop_mapped(l.host_up + (size_t) e * l.up_bytes, l.up_bytes);   // (or the check takes the RAM it checks)
            g4cpu::drop_mapped(l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes);
        }
    }
    void store_flies(const ExpertStore::Job& j, int by) {
        for (int i : {j.entry, j.from})
            if (i >= 0) store.flying[i] = (uint8_t) (store.flying[i] + by);
    }
    // Other programs want the RAM: pieces of it back, the ordinary ones first.  Their experts leave the GPU's table with the
    // next step's first kernel, so the memory goes once the step after that one is done, and no thread is at it
    void store_shrink() {
        bool closing = false;
        for (auto& c : store.pieces) {
            if (c.gone || c.closed == 0) continue;
            const auto in = [&](int entry) { return entry >= c.first && entry < c.first + c.n; };
            bool busy = tok.seq - c.closed < 2;
            for (int i = c.first; i < c.first + c.n; ++i) busy |= store.flying[i] != 0;
            for (const auto& j : store.next) busy |= in(j.entry) || in(j.from);
            for (const auto& j : adm_jobs) {
                busy |= j->entry >= 0 && in(j->entry);
                for (int i = c.first; j->from && i < c.first + c.n; ++i) busy |= j->from == store.at[i];
            }
            if (busy) closing = true;
            else store_release(c);
        }
        const double free_gb = store_free_gb(), soon = store_soon(free_gb);
        if (!closing) store_close(free_gb, soon);
    }
    // the GB to act on, of those free now: fewer while another program takes them
    double store_soon(double free_gb) {
        if (store.filling == 0) return store.watch.soon(now_s(), free_gb);
        store.watch.reset();   // (it is the engine that takes them)
        return free_gb;
    }
    void store_release(ExpertStore::Piece& c) {
        if (c.pinned) CK(cudaHostUnregister(c.p));
        if (!c.pinned && store.lend) strata::moe::LentRam::give((uint8_t*) c.p, STORE_PLAIN + 64);
        else ::operator delete(c.p, std::align_val_t(4096));
        c.gone = true;
    }
    // no expert in the last pieces any more, as many as bring what is free back to NEMO_LINK_FREE
    void store_close(double free_gb, double soon) {
        if (store.least <= 0 || soon >= store.least) return;
        int pinned = 0, had = 0, closed = 0;
        for (const auto& c : store.pieces) pinned += c.pinned && !c.gone && c.closed == 0;
        double room = soon;
        for (size_t k = store.pieces.size(); k-- > 0 && room < store.least;) {
            auto& c = store.pieces[k];
            if (c.gone || c.closed != 0) continue;
            if (c.pinned && pinned-- <= STORE_KEEP) break;   // (the cache takes in only experts that are here)
            for (int i = c.first; i < c.first + c.n; ++i) {
                if (const int x = store.key[i]; x >= 0 && store.of[x] == i) {
                    const char state = store.state[x];
                    store_leaves(x);
                    if (state == 1) store.state[x] = 1;   // (it arrives where it goes)
                    ++had;
                }
                store.cls[i] = NO_PLACE;
            }
            store.shut += c.pinned ? c.n : 0;
            c.closed = std::max(1u, tok.seq);
            room += c.bytes / 1073741824.0;
            ++closed;
        }
        if (closed == 0) return;
        for (auto* list : {&store.open, &store.spare})
            for (auto& v : *list) v.erase(std::remove_if(v.begin(), v.end(), [&](int i) { return store.cls[i] == NO_PLACE; }), v.end());
        store_count();
        std::fprintf(stderr, "nemochonk: %.1f GB of RAM free: %d experts leave it\n", free_gb, had);
    }
    void store_count() {
        store.n_open = 0;
        for (const auto& v : store.open) store.n_open += v.size();
    }
    // no request, a few times a second: RAM back to the other programs at once, or a piece of it again, one a second, where
    // they have left enough alone for STORE_CALM seconds
    void store_idle() {
        if (!store.on) return;
        store.writing = false;
        store_filled();
        if (store.filling > 0 || store.least <= 0) return;
        const double free_gb = store_free_gb(), soon = store_soon(free_gb), now = now_s();
        ExpertStore::Piece* back = nullptr;
        bool closing = false;
        for (auto& c : store.pieces) {
            if (!back && c.gone) back = &c;
            closing |= !c.gone && c.closed != 0;
        }
        const bool fits = back && nemo::RamWatch::again(free_gb, store.least, store.leave, back->bytes / 1073741824.0);
        const bool second = now - store.calm_at >= 1.0;
        if (second) store.calm_at = now;
        store.calm = fits ? store.calm + second : 0;
        const bool take = second && store.calm >= STORE_CALM;
        if (soon >= store.least && !closing && !take) return;
        // (nothing reads or writes an expert here from now on: not the GPU, not the threads)
        CK(cudaStreamSynchronize(s));
        while (!adm_jobs.empty()) {
            adm_poll();
            std::this_thread::yield();
        }
        store_go();
        for (;;) {
            store_arrived();
            if (store.coming == 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        store_close(free_gb, soon);
        for (auto& c : store.pieces)
            if (!c.gone && c.closed != 0) store_release(c);
        if (!take) return;
        store_reopen(*back);
        store.watch.reset();
    }
    // a piece given back, taken again: its entries are free
    void store_reopen(ExpertStore::Piece& c) {
        void* q = nullptr;
        uint8_t* p = c.pinned ? store_pinned(c.bytes, q) : store_plain();
        if (!p) {
            store.calm = -60;   // (not before a minute)
            return;
        }
        std::vector<const uint8_t*> as_gpu;
        for (int i = c.first; i < c.first + c.n; ++i) {
            const size_t at = (size_t) (store.at[i] - (uint8_t*) c.p);
            store.at[i] = p + at;
            as_gpu.push_back((const uint8_t*) q + at);
            if (c.pinned) store.gpu_at[i] = as_gpu.back();
            store.cls[i] = store.was[i];
            store.key[i] = -1;
            if (store.lend) store.lent[i].store(OURS, std::memory_order_relaxed);
            (c.pinned ? store.open : store.spare)[store.cls[i]].push_back(i);
        }
        if (c.pinned) {
            CK(cudaMemcpy(store.d_at + c.first, as_gpu.data(), as_gpu.size() * sizeof(as_gpu[0]), cudaMemcpyHostToDevice));
            store.shut -= c.n;
        }
        store_count();
        c.p = p;
        c.closed = 0;
        c.gone = false;
        std::fprintf(stderr, "nemochonk: %.1f GB of RAM free: %.2f GB of it for the experts again\n", store_free_gb(), c.bytes / 1073741824.0);
    }
    // once the step's first graph has published: no kernel reads the entries that change hands any more
    void store_go() {
        store_send(store.next);
        store.next.clear();
    }
    // a layer's lane is done: the GPU has waited for it, or is still at its own part.  (files: it was waiting for the disk
    // itself, which says nothing of who should compute what)
    void store_waited(int m, bool waited, bool files) {
        ++store.asked_n;
        store.idle_n += waited;
        store.waited[m] = waited && !(files && store.recent);
    }
    // before step tok.seq, of T rows: each layer's share, of 256, from how the steps of as many went (a row more is more for
    // both sides, but the mixer meanwhile takes as long)
    void store_shares(int* share, int T) {
        if (!store.on) return;
        const int last = store.rows;
        store.rows = T;
        ++store.steps_of[T];
        for (size_t m = 0; m < tok.moe.size(); ++m) {
            double& x = store.share[last][m];
            const bool late = store.late[m * FLAG] != 0 && store.late[m * FLAG] + 1 == tok.seq;
            store.late_n += late;
            if (store.adapt && (store.waited[m] || late)) x = std::min(1.0, std::max(0.05, x * (store.waited[m] ? 1.04 : 0.96)));
            store.waited[m] = 0;
            share[m] = (int) std::lround(256.0 * store.share[T][m]);
        }
    }
    void store_report() const {
        if (!store.on || tok.steps == 0) return;
        if (probe.on) std::fprintf(stderr, "nemochonk: NEMO_LINK_CHECK: %ld experts held against the file, %ld wrong\n", probe.looked, probe.wrong);
        if (store.more > 0)
            std::fprintf(stderr, "nemochonk: experts in ordinary RAM: %d places, %.2f a step read there\n", store.more, (double) store.more_n / tok.steps);
        if (store.lend) {
            int lent = 0;
            for (int i = store.cap; i < store.cap + store.more; ++i) lent += store.lent[i].load() == LENT;
            const long woken = store.woken, lost = store.lost;
            std::fprintf(stderr, "nemochonk: of them %d lent to the system now; %.2f a step taken back, %ld of %ld gone meanwhile, %.0f us each; %.1f GB of RAM free\n",
                         lent, (double) (woken + lost) / tok.steps, lost, woken + lost, store.wake_ns / 1e3 / std::max(1l, woken + lost), store_free_gb());
        }
        const auto& share = store.share[1];
        std::fprintf(stderr, "nemochonk: experts in pinned RAM: %d of %d, %ld taken in, %ld exchanged with the VRAM's and %ld by prompts; %.1f a step read by the GPU, %.0f%% of a "
                     "layer's absent ones now (%.0f to %.0f); the GPU waited for the CPU in %.0f%% of the layers, for its own reads in %.0f%%\n",
                     (int) (store.cap - store.shut - store.n_open), store.cap - store.shut, store.taken_in, store.swapped, store.kept, (double) store.brought_n / tok.steps,
                     100.0 * std::accumulate(share.begin(), share.end(), 0.0) / share.size(),
                     100.0 * *std::min_element(share.begin(), share.end()),
                     100.0 * *std::max_element(share.begin(), share.end()), 100.0 * store.idle_n / std::max(1l, store.asked_n),
                     100.0 * store.late_n / std::max(1l, store.asked_n));
        std::string by;
        for (int T = 1; T <= GRAPH_T; ++T) {
            char b[64];
            std::snprintf(b, sizeof b, "%s%.0f%% (%ld)", T > 1 ? ", " : "", 100.0 * std::accumulate(store.share[T].begin(), store.share[T].end(), 0.0) /
                          store.share[T].size(), store.steps_of[T]);
            by += b;
        }
        std::fprintf(stderr, "nemochonk: the GPU's part of a layer's absent experts by a step's tokens, 1 to %d (and the steps): %s\n", GRAPH_T, by.c_str());
    }
