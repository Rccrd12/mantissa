// token_step.inc - a generated token of mantissa-nemochonk as a fixed list of CUDA graphs (members of Engine, included by
// nemochonk_main.cu; the kernels are token_kernels.cuh's).
//
// step_batch's own path stops at every layer with experts: the router's logits come to the host, the host picks the ten
// experts and launches the ones the cache holds.  Here the GPU picks them and finds the ones it has by itself, so the
// host is only asked for the rest, and a token is one graph a layer with experts, and one more:
//   graph m   the end of the m-th layer with experts (its ten outputs summed, wherever they were computed, and the rest of
//             the layer), the layers without experts in between, then the next layer with experts: router, picks, their
//             publication to the host, the experts the cache holds, the mixer, the shared expert
//   the host  waits for the publication alone, has the lane compute the absent experts into memory the GPU reads, writes
//             where each of the ten outputs is, and lets graph m + 1 go on
//   the last  the end of the last layer with experts, the layers after it, the output head, the logits to the host
// The GPU works on the mixer and the shared expert while the lane has the layer's absent experts.  Graph m + 1 is launched
// ahead, before the host has its part of layer m: its first kernel waits for a word of the host's memory, so that a launch
// is never what the GPU waits for.  Not after a step where the lane was long over a layer (experts read from a slow disk):
// Windows stops a kernel that takes two seconds.
//
// The expert table the GPU reads changes only between two steps (its first kernel applies the changes), so the host knows
// what each layer finds.  An expert admitted to the cache is copied into its slot on another stream, and joins the table
// at the first step after its copy is done.
//
//   NEMO_STEP=0/1        this path off or on (on with an RTX 30 or 50, the cards it was run on, where the file and the CPU can:
//                        step_start)
//   NEMO_SPLIT=0/1       with NEMO_LINK, the cached experts before the mixer and those it brings in after it (on), or all after
//   NEMO_TOGETHER=0-7    a step of several tokens, the sum of: 1 its rows pick together, an absent expert several of them picked
//                        brought in once and first (k_tok_pick_rows); 2 the GPU's experts of several rows read once for them;
//                        4 (with 1 and NEMO_SPLIT) the first half of those brought in used while the others come.  7: on
//   NEMO_AHEAD=0/1       a graph launched before the host's part of the layer is done (on)
//   NEMO_STEP_GUESS=0/1  the next layer's experts guessed and read ahead from the file (on where the RAM can't hold them,
//                        unless NEMO_LINK has most of them there)

    struct TokStep {
        bool on = false, guess = false;
        int together = 7;            // NEMO_TOGETHER
        std::vector<int> moe, nth;   // the layers with experts in order, and each layer's place among them (-1)
        // host memory the GPU reads and writes, and the same as the GPU addresses it (d_)
        nemo::TokIn *in = nullptr, *d_in = nullptr;
        float *rows = nullptr, *d_rows = nullptr;                  // [GRAPH_T][E] the input rows
        int2 *delta = nullptr, *d_delta = nullptr;                 // [DELTAS] the expert table's changes
        int *src = nullptr, *d_src = nullptr;                      // [GRAPH_T * n_used] where a pick's output is (k_tok_sum)
        float *yh = nullptr, *d_yh = nullptr;                      // [GRAPH_T * n_used][latent] the lane's outputs
        float *lat = nullptr, *d_lat = nullptr;                    // [GRAPH_T][latent] the experts' input
        nemo::TokPub *pub = nullptr, *d_pub = nullptr;             // [moe][GRAPH_T]
        float *logits = nullptr, *d_logits = nullptr;              // [GRAPH_T][n_vocab]
        volatile unsigned *done = nullptr, *d_done = nullptr;      // the logits' flag
        // [moe * FLAG] the host's part of a layer is done; the GPU had to wait for it
        volatile unsigned *go = nullptr, *d_go = nullptr, *held = nullptr, *d_held = nullptr;
        bool ahead = true;
        double longest = 1.0;                                      // the last step's longest wait for the lane (s)
        // on the GPU
        nemo::TokRow* row = nullptr;                               // [GRAPH_T]
        int* share = nullptr;                                      // [TOK_LAYERS] TokIn's
        int* tab = nullptr;                                        // [moe][n_expert] an expert's slot, -1: not in the cache
        const unsigned char** slot_at = nullptr;                   // [n_slots] where they start
        float* bias = nullptr;                                     // [moe][n_expert]
        const unsigned char** at = nullptr;                        // [GRAPH_T * n_used] the picks' matrices, nullptr: absent
        const unsigned char** later = nullptr;                     // [2] the same for those on their way in, nullptr: in `at` too
        cudaEvent_t half = nullptr;                                // the first of the two is there (as the graphs are captured)
        float *wts = nullptr, *conv = nullptr, *hid = nullptr, *logits_g = nullptr;
        float *e_up = nullptr, *e_dn = nullptr;                    // the picks' hidden rows and outputs
        uint8_t* e_q = nullptr;
        // the same for expert_kernels.hpp's products, their inputs rounded as trunk_quant does: [GRAPH_T] the latent, the
        // picks' hidden rows
        bool own_experts = false;
        void *lat_q = nullptr, *hid_q = nullptr;
        float *lat_s = nullptr, *hid_s = nullptr;
        float *sc = nullptr, *po = nullptr, *pm = nullptr;         // the attention's scratch, a row each
        size_t sc_row = 0;
        int* idx = nullptr;
        std::vector<cudaGraphExec_t> graphs[5][2][2];              // [rows][the attention reads the indexer's positions only][every_score]
        unsigned seq = 0;
        // the host's copy of the table, and the expert each slot is in it for
        std::vector<int> where, key, touched;
        std::vector<std::pair<int, int>> missed;                   // (layer, expert) the last step computed on the CPU
        std::vector<unsigned> asked;                               // [moe * n_expert] the step an absent expert was last asked of the file
        long steps = 0;
        // NEMO_PROFILE: the kinds of time a step has, by its rows, but for the first steps of a size (its graphs' capture)
        struct { double start = 0, launch = 0, flag = 0, cpu = 0, next = 0, end = 0; long steps = 0, absent = 0, seen = 0; } t[5];
        // the lane's layers: [0] every expert in RAM of ours, [1] one or more read from the file
        struct { long n = 0, late = 0; double t = 0, most = 0; } lane[2];
        long on_way = 0;                                            // (experts read in the buffer they left the VRAM through)
        long from_file_then = 0;                                   // (from_file at the last step's end)
        long from_file = 0, met = 0, guessed = 0;                  // (experts: read from the file; of them already there or on their way; guessed)
    } tok;
    static constexpr double LANE_LATE = 300e-6;   // (a layer's lane, in tok.lane's late: past it the GPU has nothing left to do)
    static constexpr int DELTAS = 1024, FLAG = 32;   // (FLAG: words between two flags, a line of their own)
    static constexpr unsigned ASK_AGAIN = 256;   // (the steps after which an expert may have left the RAM)

    template <class P> static void mapped(P*& h, P*& d, size_t n) {
        void *p = nullptr, *q = nullptr;
        CK(cudaHostAlloc(&p, n * sizeof(P), cudaHostAllocMapped));
        std::memset(p, 0, n * sizeof(P));
        CK(cudaHostGetDevicePointer(&q, p, 0));
        h = (P*) p;
        d = (P*) q;
    }
    bool step_on = false;
    int cuda_cc() const {   // (86: an RTX 30, 89: 40, 120: 50)
        int d = 0, major = 0, minor = 0;
        CK(cudaGetDevice(&d));
        CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d));
        CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d));
        return major * 10 + minor;
    }
    // what this model or this PC has that the graphs can't take, nullptr: nothing.  ffe: each layer's experts' width, 0: none
    const char* step_lacks(const std::vector<int>& ffe) {
        if (lane_threads() <= 0 || !g4cpu::available()) return "no CPU lane";
        if (n_head != 16 || head != 256 || idx_heads != 4 || idx_dim != 128 || R != 3) return "the attention's sizes";
        size_t layers = 0;
        for (int i = 0; i < n_layer; ++i) {
            if (ffe[i] <= 0) continue;
            ++layers;
            if (ffe[i] % 256 != 0) return "the experts' width";
            for (const char* w : {"up", "down"}) {
                const auto* t = T("blk." + std::to_string(i) + ".ffn_" + w + "_exps.weight");
                if (!g4cpu::fast(t->type) || !k::iq_mmvq_experts_at(t->type, nullptr, 0, 0, nullptr, 0, 1, nullptr, 256, 256, s))
                    return "an expert type";
            }
        }
        if (layers == 0) return "no experts";
        if (latent % 256 != 0 || latent > 1024 || n_expert > 1024 || n_used > nemo::TOK_USED || layers > nemo::TOK_LAYERS)
            return "the experts' sizes";
        return nullptr;
    }
    void step_start(const std::vector<int>& ffe) {
        // (an RTX 3070 on 15 CPUs of an EPYC 7302P, 2026-12-31: 86.4 tok/s, 45.3 a launch at a time, the same answers)
        const int cc = cuda_cc();
        const bool ran = cc / 10 == 12 || cc == 86;
        if (!env_on("NEMO_STEP", ran)) return;
        const char* why = step_lacks(ffe);
        step_on = !why;
        if (why) std::fprintf(stderr, "nemochonk: a token one launch at a time, not in graphs: %s\n", why);
    }
    // the buffers of this path, before the expert cache takes the rest of the VRAM
    void tok_init() {
        if (!step_on) return;
        int F = 0;
        uint64_t experts = 0;
        for (int i = 0; i < n_layer; ++i) {
            const Layer& l = L[i];
            if (l.ffn != Ffn::Moe) continue;
            tok.moe.push_back(i);
            F = std::max(F, l.n_ff_exp);
            experts += (uint64_t) n_expert * (l.up_bytes + l.dn_bytes);
        }
        const size_t nm = tok.moe.size(), T = GRAPH_T, np = T * n_used;
        tok.nth.assign(L.size(), -1);
        for (size_t m = 0; m < nm; ++m) tok.nth[tok.moe[m]] = (int) m;
        mapped(tok.in, tok.d_in, 1);
        mapped(tok.rows, tok.d_rows, T * E);
        mapped(tok.delta, tok.d_delta, DELTAS);
        mapped(tok.src, tok.d_src, np);
        mapped(tok.yh, tok.d_yh, np * latent);
        mapped(tok.lat, tok.d_lat, T * latent);
        mapped(tok.pub, tok.d_pub, nm * T);
        mapped(tok.logits, tok.d_logits, T * n_vocab);
        mapped(tok.done, tok.d_done, 64);
        mapped(tok.go, tok.d_go, nm * FLAG);
        mapped(tok.held, tok.d_held, nm * FLAG);
        tok.ahead = env_on("NEMO_AHEAD", true);
        CK(cudaMalloc(&tok.row, T * sizeof(nemo::TokRow)));
        CK(cudaMalloc(&tok.share, nemo::TOK_LAYERS * sizeof(int)));
        CK(cudaMalloc(&tok.tab, nm * n_expert * 4));
        CK(cudaMemset(tok.tab, 0xff, nm * n_expert * 4));
        tok.bias = dalloc(nm * n_expert);
        for (size_t m = 0; m < nm; ++m)
            CK(cudaMemcpy(tok.bias + m * n_expert, L[tok.moe[m]].bias.data(), (size_t) n_expert * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&tok.at, np * sizeof(void*)));
        if (env_on("NEMO_SPLIT", true)) CK(cudaMalloc(&tok.later, 2 * np * sizeof(void*)));
        tok.wts = dalloc(np);
        tok.conv = dalloc(T * C);
        tok.hid = dalloc(T * E);
        tok.logits_g = mtp ? nullptr : dalloc(T * n_vocab);   // (with MTP: logits_all)
        tok.e_up = dalloc(np * F);
        tok.e_dn = dalloc(np * latent);
        CK(cudaMalloc(&tok.e_q, k::native_q8_1_bytes(F, 1) * np));
        tok.own_experts = trunk && env_on("NEMO_EXPERTS", true);
        for (int i : tok.moe)
            tok.own_experts &= nemo::expert_supported(L[i].up_type, latent, L[i].n_ff_exp) && nemo::expert_supported(L[i].dn_type, L[i].n_ff_exp, latent);
        if (tok.own_experts) {
            CK(cudaMalloc(&tok.lat_q, T * latent));
            CK(cudaMalloc(&tok.hid_q, np * F));
            tok.lat_s = dalloc(T * latent / 32 * 2);
            tok.hid_s = dalloc(np * F / 32 * 2);
        }
        tok.sc_row = ((size_t) max_ctx + 3) / 4 * 4;
        tok.sc = dalloc(T * tok.sc_row);
        CK(cudaMalloc(&tok.idx, T * idx_top_k * 4));
        tok.po = dalloc(T * 16 * nemo::TOK_SPLITS * 256);
        tok.pm = dalloc(T * 16 * nemo::TOK_SPLITS * 2);
        tok.where.assign(nm * n_expert, -1);
        tok.asked.assign(nm * n_expert, 0);
        tok.together = env_int("NEMO_TOGETHER", 7, 0, 31);
        CK(cudaEventCreateWithFlags(&tok.half, cudaEventDisableTiming));
        tok.guess = env_on("NEMO_STEP_GUESS", experts > g4cpu::ram_bytes() / 10 * 6);
        tok.on = true;
        store_init();
        if (store.on && !std::getenv("NEMO_STEP_GUESS")) tok.guess = false;   // (few of them are only in the file then)
        if (store.on && env_on("NEMO_DIRECT", false) && !incoming.open(exp_files, INCOMING, slot_bytes))
            std::fprintf(stderr, "nemochonk: NEMO_DIRECT: no reads past the file cache\n");
    }

    // ---- NEMO_DIRECT=1: the experts only the file has, read past the system's file cache (incoming.hpp).  Off: faster in
    // the bench, slower here, 2.4 ms a layer against 0.9 on the laptop
    strata::moe::Incoming incoming;
    static constexpr int INCOMING = 48;   // (more than a layer of a step picks)
    // a slot for expert e of layer l, the m-th with experts, held for its job; -1: none
    int incoming_slot(const Layer& l, int m, int e) {
        if (!incoming.on() || l.exp_file < 0) return -1;
        const int x = m * n_expert + e;
        int k = incoming.find(x);
        if (k >= 0) incoming.needed(k), ++tok.met;
        else k = incoming.place(x, {l.exp_file, l.up_foff + (uint64_t) e * l.up_bytes, l.up_bytes},
                                {l.exp_file, l.dn_foff + (uint64_t) e * l.dn_bytes, l.dn_bytes});
        if (k >= 0) incoming.hold(k, 1);
        return k;
    }
    // a slot's pieces asked of the disk, then no longer held
    void incoming_ask(int slot) {
        for (int p = 0; p < incoming.pieces(slot); ++p) incoming.ask(slot, p);
        incoming.hold(slot, -1);
    }
    // the slot x was read into, if it is still there, held for a job
    int incoming_held(int x) {
        const int k = incoming.find(x);
        if (k >= 0) incoming.hold(k, 1);
        return k;
    }
    bool incoming_copy(int slot, const Layer& l, uint8_t* to) {
        if (slot < 0) return false;
        const uint8_t* up = incoming.wait(slot, 0, 0, l.up_bytes, g4cpu::rest_turn);
        const uint8_t* dn = incoming.wait(slot, 1, 0, l.dn_bytes, g4cpu::rest_turn);
        if (!up || !dn) return false;
        std::memcpy(to, up, l.up_bytes);
        std::memcpy(to + l.up_bytes, dn, l.dn_bytes);
        return true;
    }

    // ---- the products with the matrices that stay on the GPU
    //   NEMO_TRUNK=0/1  trunk_kernels.hpp's, or native_mmvq's (on with NEMO_STEP's path)
    //   NEMO_EXPERTS=0/1  the same for the experts: expert_kernels.hpp's, or iq_mmvq_experts_at's (on with NEMO_TRUNK)
    //   NEMO_PDL=0/1    a product starts reading its weights while the kernel before it ends (the RTX 50 series, on)
    bool trunk = false;
    void* trunk_q = nullptr;      // [GRAPH_T][TRUNK_K] the activations rounded
    float* trunk_s = nullptr;     // and their scales
    static constexpr int TRUNK_K = 12288;
    void trunk_start() {   // (before the output head is loaded: it may be laid out for them)
        if (!step_on || !env_on("NEMO_TRUNK", true)) return;
        static_assert(GRAPH_T <= nemo::TRUNK_ROWS);
        CK(cudaMalloc(&trunk_q, (size_t) GRAPH_T * TRUNK_K));
        trunk_s = dalloc((size_t) GRAPH_T * TRUNK_K / 32 * 2);
        nemo::trunk_init(cuda_cc() >= 90 && env_on("NEMO_PDL", true), env_int("NEMO_TOGETHER", 7, 0, 31) >> 3);
        CK(cudaMalloc(&head_counts, nemo::trunk_head_counts()));
        CK(cudaMemset(head_counts, 0, nemo::trunk_head_counts()));
        trunk = true;
    }
    bool trunk_has(const DW& w) const { return trunk && w.n_in <= TRUNK_K && nemo::trunk_supported(w.type, w.n_in, w.n_out); }
    // the output head for T rows, its first n_out rows of logits (all of them: in the vocabulary's order)
    //   NEMO_HEAD2=0/1  a Q6_K or Q5_K one read in two passes: the best words of a row have the scores they had, the others -inf (on with
    //                   NEMO_TRUNK).  The sampler looks at 64, a guess' chance at those worth e^-30 of the best and more
    static constexpr int HEAD_WANT = 8192, GUESS_WANT = 2048;
    bool every_score = false;     // (a run that writes the scores out or compares them)
    uint32_t* head_counts = nullptr;
    //   NEMO_MTP_WORDS=FILE  token ids (32 bits each), the commonest first: the head's rows in that order, then the others in
    //                   the vocabulary's.  An MTP guess reads the first NEMO_MTP_VOCAB rows alone, and they have more of a text
    std::vector<int> head_words, head_row;   // the token of each row, and the row of each token; empty: the vocabulary's order
    int* d_words = nullptr;
    float* head_out = nullptr;               // [GRAPH_T][n_vocab] the scores in the rows' order
    void words_load() {
        const char* f = std::getenv("NEMO_MTP_WORDS");
        if (f == nullptr || !*f || mtp_path.empty()) return;
        std::ifstream in(f, std::ios::binary);
        std::vector<int> row(n_vocab, -1), words;
        for (uint32_t id; in.read((char*) &id, 4);)
            if (id < (uint32_t) n_vocab && row[id] < 0) row[id] = (int) words.size(), words.push_back((int) id);
        if (words.empty()) return (void) std::fprintf(stderr, "nemochonk: no token ids in %s, the vocabulary's own order\n", f);
        for (int i = 0; i < n_vocab; ++i)
            if (row[i] < 0) row[i] = (int) words.size(), words.push_back(i);
        CK(cudaMalloc(&d_words, (size_t) n_vocab * 4));
        CK(cudaMemcpy(d_words, words.data(), (size_t) n_vocab * 4, cudaMemcpyHostToDevice));
        head_out = dalloc((size_t) GRAPH_T * n_vocab);
        head_words = std::move(words), head_row = std::move(row);
    }
    void head_lin(const float* xin, float* yout, int T, int n_out, int want = HEAD_WANT) {
        const bool two = head_w.type == nemo::Q6_K_TILES || head_w.type == nemo::Q5_K_TILES;
        if (!two && !trunk_has(head_w)) {
            for (int c = 0; c < T; c += 8) {
                const int nc = std::min(8, T - c);
                k::native_quantize_q8_1(xin + (size_t) c * head_w.n_in, q8, head_w.n_in, nc, s);
                k::native_mmvq(head_w.type, head_w.p, q8, yout + (size_t) c * n_out, head_w.n_in, n_out, nc, s);
            }
            return;
        }
        for (int c = 0; c < T; c += GRAPH_T) {
            const int nc = std::min(GRAPH_T, T - c);
            nemo::trunk_quant(xin + (size_t) c * head_w.n_in, false, trunk_q, trunk_s, head_w.n_in, nc, s);
            const bool turn = !head_words.empty() && n_out == n_vocab;
            float* y = turn ? head_out : yout + (size_t) c * n_out;
            const nemo::TrunkMat w{head_w.p, head_w.type, head_w.n_in, n_out};
            if (two) nemo::trunk_head(w, trunk_q, trunk_s, every_score ? n_out : want, y, nc, head_counts, s);
            else nemo::trunk_lin(w, trunk_q, trunk_s, y, nc, s);
            if (turn) nemo::trunk_head_words(y, d_words, yout + (size_t) c * n_out, n_out, nc, s);
        }
    }
    // w x for T rows, by the matrices that read the same ones (relu: k_relu2's activation on x first, in place or not)
    struct To { const DW* w; float* y; };
    void lin(std::initializer_list<To> to, float* xin, int T, bool relu = false) {
        const int K = to.begin()->w->n_in;
        nemo::TrunkMat m[nemo::TRUNK_MANY];
        float* y[nemo::TRUNK_MANY];
        int n = 0;
        for (const To& o : to)
            if (trunk_has(*o.w)) {
                m[n] = {o.w->p, o.w->type, o.w->n_in, o.w->n_out};
                y[n++] = o.y;
            }
        if (n > 0) {
            nemo::trunk_quant(xin, relu, trunk_q, trunk_s, K, T, s);
            if (n == 1) nemo::trunk_lin(m[0], trunk_q, trunk_s, y[0], T, s);
            else nemo::trunk_lin_many(m, y, n, trunk_q, trunk_s, T, s);
        }
        if (n == (int) to.size()) return;
        if (relu) k_relu2<<<nblk((long) T * K), TB, 0, s>>>(xin, T * K);
        k::native_quantize_q8_1(xin, q8, K, T, s);
        for (const To& o : to)
            if (!trunk_has(*o.w)) k::native_mmvq(o.w->type, o.w->p, q8, o.y, o.w->n_in, o.w->n_out, T, s);
    }
    void tok_read(const float* w, const float* norm, float* y, int T) {
        nemo::k_tok_read<<<T, 1024, 0, s>>>(streams_b, n_stream, E, w, norm, y, eps);
    }
    // T rows' router logits into bq
    void tok_route(const Router& r, int T) {
        const dim3 grid((n_expert + 7) / 8, T);
        if (r.b) nemo::k_tok_router<<<grid, 256, 0, s>>>(r.b, sc_b, bq, E, n_expert);
        else nemo::k_tok_router<<<grid, 256, 0, s>>>(r.f, sc_b, bq, E, n_expert);
    }
    // layer_mix for the graphs (sel: past the indexer's top k)
    void tok_mix(Layer& l, int T, bool sel) {
        const size_t sst = (size_t) n_stream * E;
        tok_read(l.hc_attn_read, l.attn_norm, x_b, T);
        if (l.mixer == Mixer::Gdp) {
            lin({{&l.q, bq}, {&l.k, bk}, {&l.v, bv}, {&l.alpha, ba}, {&l.beta, bb}, {&l.gate, bg}}, x_b, T);
            const bool snap = (mtp || copies) && T > 1;   // (a check's rows: where to go back to)
            nemo::TokSnaps sc{}, ss{};
            for (int t = 0; snap && t < T - 1; ++t) { sc.p[t] = l.snap_conv[t]; ss.p[t] = l.snap_state[t]; }
            nemo::k_tok_conv<<<nblk(C), TB, 0, s>>>(bq, bk, bv, l.q.n_out, l.k.n_out, l.conv_state, l.conv_w, tok.conv, C, T, sc);
            nemo::k_tok_gdp<128, 64, 3><<<H, 256, 0, s>>>(tok.conv, ba, bb, bg, l.dt_b, l.ssm_a, l.ssm_norm, decay_min, eps,
                                                          l.state, bo, H, T, (size_t) C, ss);
        } else {
            lin({{&l.q, bq}, {&l.k, bk}, {&l.v, bv}, {&l.ik, ba}}, x_b, T);
            nemo::k_tok_keys<<<T, 256, 0, s>>>(bk, bv, ba, l.ik_norm, l.ik_norm_b, ln_eps, l.Kc, l.Vc, l.IKc, tok.row);
            if (sel) {
                lin({{&l.iproj, bg}}, x_b, T);
                k_layernorm<<<dim3(1, T), TB, 0, s>>>(x_b, l.iq_norm, l.iq_norm_b, bk, E, ln_eps, E, E);
                lin({{&l.iq_b, bv}}, bk, T);
                constexpr int blocks = 72;
                nemo::k_tok_scores<<<dim3(blocks, T), 256, 0, s>>>(bv, l.IKc, bg, 1.0f / std::sqrt((float) (idx_dim * idx_heads)),
                                                                   tok.sc, tok.sc_row, tok.row, blocks);
                nemo::k_tok_topk<<<T, 256, 0, s>>>(tok.sc, tok.sc_row, tok.idx, idx_top_k, tok.row);
            }
            nemo::k_tok_attn<<<dim3(nemo::TOK_SPLITS, T), 512, 0, s>>>(bq, l.Kc, l.Vc, sel ? tok.idx : nullptr, idx_top_k, tok.po,
                                                                       tok.pm, tok.row);
            nemo::k_tok_merge<<<dim3(16, T), 256, 0, s>>>(tok.po, tok.pm, bo);
        }
        lin({{&l.o, mix_b}}, bo, T);
        k_hc_write<<<dim3(nblk(E), T), TB, 0, s>>>(streams_b, n_stream, E, l.hc_attn_mix, l.hc_attn_write, mix_b, sst, E);
    }
    // the experts whose matrices `which` has, each row's at once (again: the latent is as the last call left it)
    void tok_experts(const Layer& l, int T, const unsigned char* const* which, bool again = false) {
        const int F = l.n_ff_exp, np = T * n_used;
        if (tok.own_experts) {
            const bool once = tok.together & 2;
            if (!again) nemo::trunk_quant(lat_b, false, tok.lat_q, tok.lat_s, latent, T, s);
            nemo::expert_rows(l.up_type, which, 0, n_used, T, false, tok.lat_q, tok.lat_s, latent, F, tok.e_up, s, once,
                              !again);   // (again: the kernel before it may be the one that brings them)
            nemo::expert_hidden(which, tok.e_up, l.dn_signs, tok.hid_q, tok.hid_s, F, np, s);
            nemo::expert_rows(l.dn_type, which, l.up_bytes, n_used, T, true, tok.hid_q, tok.hid_s, F, latent, tok.e_dn, s, once, true);
            return;
        }
        const void* const* at = (const void* const*) which;
        k::native_quantize_q8_1(lat_b, q8, latent, T, s);
        k::iq_mmvq_experts_at(l.up_type, at, 0, np, q8, latent / 32, n_used, tok.e_up, latent, F, s);
        k_relu2<<<nblk((long) np * F), TB, 0, s>>>(tok.e_up, np * F);
        k::rotate_quantize_q8_1_rows(tok.e_up, l.dn_signs, np, F, tok.e_q, s);   // (no signs: quantized as they are)
        k::iq_mmvq_experts_at(l.dn_type, at, l.up_bytes, np, tok.e_q, F / 32, 1, tok.e_dn, F, latent, s);
    }
    // the kernels of graph m for T rows
    void tok_slice(int m, int T, bool sel) {
        const int nm = (int) tok.moe.size();
        const size_t sst = (size_t) n_stream * E;
        if (m == 0) {
            nemo::k_tok_begin<<<nblk((long) T * E), TB, 0, s>>>(tok.d_in, tok.d_rows, tok.d_delta, tok.row, tok.tab, tok.share, streams_b, T,
                                                                n_stream, E);
        } else {
            Layer& l = L[tok.moe[m - 1]];
            nemo::k_tok_sum<<<T, 256, 0, s>>>(tok.row, tok.d_go + (m - 1) * FLAG, tok.d_held + (m - 1) * FLAG, tok.d_src, tok.e_dn, tok.d_yh, tok.wts, l.routed_norm, acc_b, n_used, latent, eps);
            lin({{&l.lat_up, bup}}, acc_b, T);
            nemo::k_tok_write<<<dim3(nblk(E), T), TB, 0, s>>>(streams_b, n_stream, E, l.hc_ffn_mix, l.hc_ffn_write, f_b, bup, sst, E);
        }
        for (int i = m ? tok.moe[m - 1] + 1 : 0, to = m < nm ? tok.moe[m] : n_layer; i < to; ++i) {
            Layer& l = L[i];
            tok_mix(l, T, sel);
            if (l.ffn != Ffn::Dense) continue;
            tok_read(l.hc_ffn_read, l.ffn_norm, y_b, T);
            lin({{&l.up, bup}}, y_b, T);
            lin({{&l.down, f_b}}, bup, T, true);
            layer_back(i, T);
        }
        if (m == nm) {
            float *hid = mtp ? hid_b : tok.hid, *lg = mtp ? logits_all : tok.logits_g;
            tok_read(hc_head_read, out_norm, hid, T);
            head_lin(hid, lg, T, n_vocab);
            const long n = (long) T * n_vocab;
            nemo::k_tok_to_host<<<nblk((n + 3) / 4), TB, 0, s>>>(lg, tok.d_logits, n);
            nemo::k_tok_flag<<<1, 1, 0, s>>>(tok.row, tok.d_done);
            return;
        }
        const int li = tok.moe[m];
        Layer& l = L[li];
        tok_read(l.hc_moe_read, l.pre_exp_norm, sc_b, T);
        tok_route(l.router, T);
        lin({{&l.lat_down, lat_b}}, sc_b, T);
        if (l.up_signs) k::rotate128(lat_b, l.up_signs, latent, T, s);
        static_assert(GRAPH_T <= nemo::TOK_ROWS);
        const float* bias = tok.bias + (size_t) m * n_expert;
        const int* tab = tok.tab + (size_t) m * n_expert;
        nemo::TokPub* pub = tok.d_pub + (size_t) m * GRAPH_T;
        const unsigned char** later = store.on ? tok.later : nullptr;
        const bool together = store.on && T > 1 && (tok.together & 1), halves = together && later && (tok.together & 4);
        const unsigned char** last = halves ? later + (size_t) GRAPH_T * n_used : nullptr;
        const int first = halves ? (T + 1) / 2 : T;   // (the rows whose rooms the first launch fills)
        if (together)
            nemo::k_tok_pick_rows<<<1, T * 256, 0, s>>>(bq, bias, tab, tok.slot_at, store.d_at, tok.share + m, store.room, slot_bytes,
                                                        store.from, tok.at, later, last, first, tok.wts, n_expert, n_used, w_scale,
                                                        (int) w_norm, (int) bias_on_logits, tok.row, lat_b, latent, tok.d_lat, pub);
        else
            nemo::k_tok_pick<<<T, 256, 0, s>>>(bq, bias, tab, tok.slot_at, store.d_at, tok.share + m, store.room, slot_bytes,
                                               store.from, tok.at, later, tok.wts, n_expert, n_used, w_scale, (int) w_norm,
                                               (int) bias_on_logits, tok.row, lat_b, latent, tok.d_lat, pub);
        if (tok.guess && m + 1 < nm) {
            tok_route(L[tok.moe[m + 1]].router, T);
            nemo::k_tok_guess<<<T, 256, 0, s>>>(bq, tok.bias + (size_t) (m + 1) * n_expert, n_expert, n_used, (int) bias_on_logits,
                                                tok.row, tok.d_pub + (size_t) m * GRAPH_T);
        }
        // those the pinned RAM holds, on a branch of the graph: they come in while the mixer runs
        if (store.on) {
            CK(cudaEventRecord(store.picked, s));
            CK(cudaStreamWaitEvent(store.s, store.picked, 0));
            for (int r = 0; r < T; r += first) {
                store_fetch(store.blocks, store.deep, std::min(first, T - r), l.up_bytes + l.dn_bytes, store.mixed + m * FLAG,
                            store.d_late + m * FLAG, store.s, r);
                CK(cudaEventRecord(r + first < T ? tok.half : store.brought, store.s));
            }
            nemo::trunk_spare(store.blocks * first);
        }
        // (those the cache holds: before the mixer, which leaves the ones on their way more time)
        if (!store.on || tok.later) tok_experts(l, T, tok.at);
        // the mixer and the shared expert
        tok_mix(l, T, sel);
        tok_read(l.hc_ffn_read, l.ffn_norm, y_b, T);
        lin({{&l.sh_up, bup}}, y_b, T);
        lin({{&l.sh_down, f_b}}, bup, T, true);
        if (store.on) {
            nemo::k_tok_done<<<1, 1, 0, s>>>(tok.row, store.mixed + m * FLAG);
            if (halves) {
                nemo::trunk_spare(store.blocks * (T - first));
                CK(cudaStreamWaitEvent(s, tok.half, 0));
                tok_experts(l, T, later, true);
            }
            nemo::trunk_spare(0);
            CK(cudaStreamWaitEvent(s, store.brought, 0));
            tok_experts(l, T, halves ? last : later ? later : tok.at, later != nullptr);
        }
    }
    void tok_capture(int T, bool sel) {
        const double t0 = now_s();
        auto& gs = tok.graphs[T][sel][every_score];
        size_t nodes = 0;
        CK(cudaStreamSynchronize(s));
        if (!tok.slot_at) {
            std::vector<const uint8_t*> at;
            for (int i = 0; i < n_slots; ++i) at.push_back(slot_ptr(i));
            CK(cudaMalloc(&tok.slot_at, at.size() * sizeof(at[0])));
            CK(cudaMemcpy(tok.slot_at, at.data(), at.size() * sizeof(at[0]), cudaMemcpyHostToDevice));
        }
        for (int m = 0; m <= (int) tok.moe.size(); ++m) {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            size_t n = 0;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            tok_slice(m, T, sel);
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGetLastError());   // (a launch the capture refused says so only here)
            CK(cudaGraphGetNodes(gr, nullptr, &n));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphDestroy(gr));
            gs.push_back(ge);
            nodes += n;
        }
        std::fprintf(stderr, "nemochonk: a step of %d token%s: %zu graphs, %zu kernels (%s), captured in %.0f ms\n", T,
                     T > 1 ? "s" : "", gs.size(), nodes, sel ? "the indexer's positions" : "every position", (now_s() - t0) * 1e3);
    }

    // NEMO_ADMIT_OVER=n   how much more than a slot's expert an absent one must have been picked to take its place, in
    //                     sixteenths (0)
    const uint32_t admit_over = (uint32_t) env_int("NEMO_ADMIT_OVER", 0, 0, 64);
    // The step's absent experts into the cache, those picked most in the place of the ones picked least, as many as
    // there are buffers for their copies
    void tok_admit() {
        auto& c = tok.missed;
        const auto f = [&](const std::pair<int, int>& x) { return freq[(size_t) x.first * n_expert + x.second]; };
        c.erase(std::remove_if(c.begin(), c.end(), [&](const std::pair<int, int>& x) {
            return f(x) < 2 * PICK || !may_admit(x.first, x.second) || slot_of.count(x.first << 16 | x.second) ||
                   std::any_of(adm_jobs.begin(), adm_jobs.end(), [&](const auto& j) { return j->li == x.first && j->e == x.second; });
        }), c.end());
        const size_t room = adm_async ? (size_t) std::min<std::ptrdiff_t>(8, std::count(adm_buf_busy.begin(), adm_buf_busy.end(), 0)) : 0;
        const size_t n = std::min(room, c.size());
        if (n > 0) {
            std::partial_sort(c.begin(), c.begin() + (long) n, c.end(), [&](const auto& a, const auto& b) { return f(a) > f(b); });
            std::vector<std::vector<std::tuple<uint32_t, uint64_t, int>>> out(sizes.bytes.size());   // by size: (picks, last use, slot)
            for (size_t i = 0; i < n; ++i) out[L[c[i].first].cls].emplace_back();   // (the sizes asked for)
            for (auto& v : out) v.resize(v.empty() ? 0 : 1);
            for (int i = 0; i < n_slots - lent; ++i)
                if (auto& v = out[slot_cls[i]]; !v.empty() && !adm_busy[i] && !shut(i))
                    v.emplace_back(slot_freq(i), slot_key[i] < 0 ? 0 : slot_used[i] + 1, i);
            std::vector<size_t> next(out.size(), 1);
            for (auto& v : out)
                if (!v.empty()) std::partial_sort(v.begin() + 1, v.begin() + (long) std::min(n + 1, v.size()), v.end());
            for (size_t i = 0; i < n; ++i) {
                const int k = L[c[i].first].cls;
                if (next[k] >= out[k].size()) continue;
                const auto& [picks, used, sl] = out[k][next[k]];
                // (the rest of this size are picked less, for slots picked more)
                if (used > 0 && f(c[i]) <= picks + PICK + (picks * admit_over >> 4)) {
                    next[k] = out[k].size();
                    continue;
                }
                ++next[k];
                ++misses;
                copy_in_host(sl, c[i].first, c[i].second);
            }
        }
        c.clear();
    }
    // the GPU's table as the cache is now: what changed since the last step's (tok.touched, until a step has taken it)
    void tok_table() {
        tok.key.resize(n_slots, -1);
        auto& ch = tok.touched;
        const auto entry = [&](int key) { return tok.nth[key >> 16] * n_expert + (key & 0xFFFF); };
        // (an expert out of the cache: in the pinned RAM, or nowhere)
        const auto out = [&](int e) { return store.on && store.of[e] >= 0 && store.of[e] < store.cap ? -2 - store.of[e] : -1; };
        for (int e : store.changed)
            if (tok.where[e] < 0) {
                tok.where[e] = out(e);
                ch.push_back(e);
            }
        store.changed.clear();
        std::vector<int> in;
        for (int i = 0; i < n_slots; ++i) {
            // (the MTP head's experts share the slots, but it has a path of its own)
            const int now = slot_key[i] >= 0 && tok.nth[slot_key[i] >> 16] >= 0 ? slot_key[i] : -1;
            if (tok.key[i] == now) continue;
            if (tok.key[i] >= 0) {
                const int e = entry(tok.key[i]);
                if (tok.where[e] == i) tok.where[e] = out(e);
                ch.push_back(e);
            }
            tok.key[i] = now;
            if (now >= 0) in.push_back(i);
        }
        for (int i : in) {
            const int e = entry(tok.key[i]);
            tok.where[e] = i;
            ch.push_back(e);
        }
        std::sort(ch.begin(), ch.end());
        ch.erase(std::unique(ch.begin(), ch.end()), ch.end());
        if ((int) ch.size() > DELTAS) {
            CK(cudaMemcpyAsync(tok.tab, tok.where.data(), tok.where.size() * 4, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            ch.clear();
        }
        for (size_t i = 0; i < ch.size(); ++i) tok.delta[i] = {ch[i], tok.where[ch[i]]};
        tok.in->n_delta = (int) ch.size();
    }

    // until the GPU has written seq there
    void tok_wait(const volatile unsigned* flag, unsigned seq) {
        unsigned v;
        for (unsigned n = 1; (v = *flag) != seq; ++n) {
            g4cpu::wait_turn(flag, v);
            if (n & 0x3FFFF) continue;
            const cudaError_t e = cudaStreamQuery(s);
            if (e == cudaErrorNotReady) continue;
            CK(e);
            if (*flag != seq) die("the GPU finished a layer without publishing it");
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    void tok_launch(cudaGraphExec_t g) {
        std::atomic_thread_fence(std::memory_order_seq_cst);   // (what the graph reads of the host's, before it)
        CK(cudaGraphLaunch(g, s));
        cudaStreamQuery(s);   // (Windows: off to the GPU now)
    }

    // an expert the lane computes, for the rows that picked it: its input row t, its output's row of tok.yh.
    // up, dn: its matrices, nullptr: in the file, and on their way into `incoming`'s slot (-1: not there)
    struct LaneJob { int e, n; int t[4], out[4]; const uint8_t *up, *dn; int slot = -1; };
    // n bytes of an expert of the file, from `at` on in its up matrix or its down one: where its slot has them, else into a
    // buffer of the calling thread's (valid until its next call).  A page the process hasn't touched yet, or gave back, costs
    // it a fault every 4 KB in the file's mapping: some 300 us an expert, where the lane has 100
    const uint8_t* lane_part(const Layer& l, const LaneJob& j, bool dn, size_t at, size_t n) {
        const int e = j.e;
        if (j.slot >= 0)
            if (const uint8_t* p = incoming.wait(j.slot, dn, at, n, g4cpu::rest_turn)) return p;
        thread_local strata::moe::FileReads rd;
        thread_local std::vector<uint8_t> room;
        if (l.exp_file >= 0 && !rd.ready()) rd.open(exp_files, 1);
        if (room.size() < n + 64) room.resize(n + 64);   // (the products' loads may end past the last row)
        const uint64_t from = dn ? l.dn_foff + (uint64_t) e * l.dn_bytes : l.up_foff + (uint64_t) e * l.up_bytes;
        if (!rd.read(0, l.exp_file, from + at, room.data(), n))
            return (dn ? l.host_dn + (size_t) e * l.dn_bytes : l.host_up + (size_t) e * l.up_bytes) + at;
        return room.data();
    }
    // jobs' experts of layer l, their outputs into tok.yh.  One batch for the pool: the pieces to ask of the disk, then the
    // experts that are in RAM, then those that aren't (last in jobs).  Of each kind every up product's rows, then the
    // down's, a down waiting for its own expert's ups alone
    void lane_step(const Layer& l, const LaneJob* jobs, int ne, int np) {
        const int F = l.n_ff_exp, upc = lane_up_chunk, upn = F / upc, dnc = step_dn_chunk, dnn = (latent + dnc - 1) / dnc;
        const size_t up_rb = l.up_bytes / F, dn_rb = l.dn_bytes / latent;
        if ((int) hid.size() < np) {
            hid.resize(np, std::vector<float>(F));
            dout.resize(np, std::vector<float>(latent));
            q_hid.resize(np);
        }
        bool used[GRAPH_T] = {};
        for (int m = 0; m < ne; ++m)
            for (int k = 0; k < jobs[m].n; ++k) used[jobs[m].t[k]] = true;
        for (int t = 0; t < GRAPH_T; ++t) {
            if (!used[t]) continue;
            q_lat_b[t].blocks = g4cpu::reads_blocks(l.up_type);
            g4cpu::quantize(tok.lat + (size_t) t * latent, latent, q_lat_b[t]);
        }
        for (int k = 0; k < np; ++k) {
            q_hid[k].blocks = g4cpu::reads_blocks(l.dn_type);
            g4cpu::quantize_prepare(F, q_hid[k]);
        }
        std::atomic<int> ups[GRAPH_T * nemo::TOK_USED];
        for (int m = 0; m < ne; ++m) ups[m].store(0, std::memory_order_relaxed);
        int near_n = 0, asks = 0;
        while (near_n < ne && jobs[near_n].slot < 0) ++near_n;
        for (int m = near_n; m < ne; ++m) asks += incoming.pieces(jobs[m].slot);
        pool->run(asks + ne * (upn + dnn), [&](int it) {
            if (it < asks) {
                int m = near_n;
                for (; it >= incoming.pieces(jobs[m].slot); ++m) it -= incoming.pieces(jobs[m].slot);
                incoming.ask(jobs[m].slot, it);
                return;
            }
            const auto [down, m, part] = strata::moe::lane_order(it - asks, ne, near_n, upn, dnn);
            const LaneJob& j = jobs[m];
            if (!down) {
                const int r0 = part * upc, r1 = r0 + upc;
                const uint8_t* w = j.up ? j.up + r0 * up_rb : lane_part(l, j, false, r0 * up_rb, upc * up_rb);
                const g4cpu::Q8* x[4];
                float* y[4];
                for (int k = 0; k < j.n; ++k) x[k] = &q_lat_b[j.t[k]], y[k] = hid[j.out[k]].data() + r0;
                g4cpu::rows_multi(l.up_type, w, up_rb, 0, upc, x, j.n, y);
                for (int k = 0; k < j.n; ++k) {
                    float* h = hid[j.out[k]].data();
                    g4cpu::relu2_tanh16(h + r0, upc);
                    if (l.dn_signs_h) g4cpu::rotate(h + r0, l.dn_signs_h + r0, upc);
                    g4cpu::quantize_range(h, r0 / 256, r1 / 256, q_hid[j.out[k]]);
                }
                ups[m].fetch_add(1, std::memory_order_release);
                return;
            }
            const int r0 = part * dnc, r1 = std::min(latent, r0 + dnc);
            const uint8_t* w = j.dn ? j.dn + r0 * dn_rb : lane_part(l, j, true, r0 * dn_rb, (r1 - r0) * dn_rb);
            while (ups[m].load(std::memory_order_acquire) < upn) g4cpu::pause();   // (a worker has each of them already)
            const g4cpu::Q8* x[4];
            float* y[4];
            for (int k = 0; k < j.n; ++k) x[k] = &q_hid[j.out[k]], y[k] = tok.yh + (size_t) j.out[k] * latent + r0;
            g4cpu::rows_multi(l.dn_type, w, dn_rb, 0, r1 - r0, x, j.n, y);
        });
        ++lane_calls;
    }

    bool tok_ready(int T) const { return tok.on && lane && attn_idx && T <= GRAPH_T; }
    // step_batch by the graphs
    void tok_step(const int* toks, int T, int p, bool want_logits, bool all_logits) {
        const auto now = [&] { return prof ? now_s() : 0.0; };
        double t0 = now();
        const auto lap = [&](double& into) {
            const double t = now();
            into += t - t0;
            t0 = t;
        };
        store.writing = true;
        const bool sel = p + T > idx_top_k;
        auto& gs = tok.graphs[T][sel][every_score];
        if (gs.empty()) tok_capture(T, sel);
        auto& tl = tok.t[T];
        if (++tl.seen == 3) tl = {}, tl.seen = 3;
        for (int t = 0; t < T; ++t)
            if (toks[t] < 0 || toks[t] >= n_vocab) die("token " + std::to_string(toks[t]) + " out of the vocabulary");
        tok_table();   // (most of it since the last step's end)
        const unsigned seq = ++tok.seq ? tok.seq : ++tok.seq;   // (0: the flags as they are made)
        tok.in->pos = p;
        tok.in->seq = seq;
        store_shares(tok.in->share, T);
        input_rows(toks, T, p, tok.rows, E);
        lap(tl.start);
        LaneJob jobs[GRAPH_T * nemo::TOK_USED];
        const bool ahead = tok.ahead && tok.longest < 0.1;
        double longest = 0.0;
        tok_launch(gs[0]);
        tok.touched.clear();
        for (int m = 0; m < (int) tok.moe.size(); ++m) {
            if (ahead) tok_launch(gs[m + 1]);
            lap(tl.launch);
            const nemo::TokPub* pub = tok.pub + (size_t) m * GRAPH_T;
            for (int t = 0; t < T; ++t) tok_wait(&pub[t].flag, seq);
            lap(tl.flag);
            if (m == 0) store_go();
            const double t_lane = now_s();
            const int li = tok.moe[m];
            const Layer& l = L[li];
            const int* where = tok.where.data() + (size_t) m * n_expert;
            int ne = 0, np = 0, brought = 0;
            const size_t m0 = tok.missed.size();
            const auto miss = [&](int e) {   // (once, whichever rows picked it)
                const std::pair<int, int> x(li, e);
                if (std::find(tok.missed.begin() + (long) m0, tok.missed.end(), x) == tok.missed.end()) tok.missed.push_back(x);
            };
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < n_used; ++i) {
                    const int e = pub[t].ids[i];
                    picked(li, e);
                    int& src = tok.src[t * n_used + i];
                    if (where[e] >= 0) {
                        slot_used[where[e]] = ++tick;
                        ++hits;
                        src = -1;
                        continue;
                    }
                    if (store.on && (pub[t].own >> i & 1u)) {   // (the GPU's own, and one for the cache too)
                        src = -1;
                        ++brought;
                        miss(e);
                        continue;
                    }
                    int j = 0;
                    while (j < ne && jobs[j].e != e) ++j;
                    if (j == ne) {
                        LaneJob& n = jobs[ne++] = {e, 0, {}, {}, nullptr, nullptr};
                        if (where[e] < -1) {
                            n.up = store.at[-2 - where[e]];
                            n.dn = n.up + l.up_bytes;
                        } else if ((n.up = in_ram(l, e))) {   // (ordinary RAM)
                            n.dn = n.up + l.up_bytes;
                            ++store.more_n;
                        } else if (store.on && (n.up = store_on_way(m * n_expert + e))) {
                            n.dn = n.up + l.up_bytes;
                            ++tok.on_way;
                        } else if (!store.on) {   // (nothing pinned: the RAM is the mapping's, and what it holds has no faults)
                            n.up = l.host_up + (size_t) e * l.up_bytes;
                            n.dn = l.host_dn + (size_t) e * l.dn_bytes;
                        } else {
                            n.slot = incoming_slot(l, m, e);
                        }
                    }
                    jobs[j].t[jobs[j].n] = t;
                    jobs[j].out[jobs[j].n++] = src = np++;
                }
            if (ne > 0) {
                std::stable_partition(jobs, jobs + ne, [](const LaneJob& j) { return j.slot < 0; });
                std::vector<std::pair<const void*, size_t>> r;
                for (int j = 0; j < ne; ++j)
                    if (where[jobs[j].e] == -1 && jobs[j].slot < 0) tok_ask(m, jobs[j].e, r);
                if (!r.empty()) gen_prefetch(std::move(r));
            }
            // (the next layer's likely ones, as soon as the GPU has said them: before this layer's lane or after it)
            bool looked = !tok.guess || m + 1 >= (int) tok.moe.size();
            const auto look_ahead = [&] {
                for (int t = 0; t < T && !looked; ++t)
                    if (pub[t].gflag != seq) return;
                if (std::exchange(looked, true)) return;
                std::atomic_thread_fence(std::memory_order_acquire);
                std::vector<std::pair<const void*, size_t>> r;
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < n_used; ++i) tok_guessed(m + 1, pub[t].guess[i], r);
                if (!r.empty()) gen_prefetch(std::move(r), false);
            };
            look_ahead();
            if (ne > 0) {
                const double t_in = now_s();
                lane_step(l, jobs, ne, np);
                const double took = now_s() - t_in;
                for (int j = 0; j < ne; ++j)
                    if (jobs[j].slot >= 0) incoming.hold(jobs[j].slot, -1);
                const int files = (int) std::count_if(jobs, jobs + ne, [](const LaneJob& j) { return !j.up; });
                auto& a = tok.lane[files > 0];
                ++a.n;
                a.late += took > LANE_LATE;
                a.t += took;
                a.most = std::max(a.most, took);
                tok.from_file += files;
                cpu_experts += np;
                tl.absent += np;
                for (int j = 0; j < ne; ++j) miss(jobs[j].e);
            }
            look_ahead();
            store.brought_n += brought;
            if (store.on && ne + brought > 0) store_waited(m, ahead ? tok.held[m * FLAG] == seq : cudaStreamQuery(s) == cudaSuccess);
            std::atomic_thread_fence(std::memory_order_release);
            tok.go[m * FLAG] = seq;
            longest = std::max(longest, now_s() - t_lane);
            lap(tl.cpu);
            if (!ahead) tok_launch(gs[m + 1]);
        }
        tok.longest = longest;
        pos = p + T;
        // (the next step's cache, while the GPU works on the output head)
        adm_poll(true);
        store_step();
        tok_admit();
        tok_table();
        lap(tl.next);
        if (want_logits || all_logits) {
            tok_wait(tok.done, seq);
            if (all_logits) all_at = tok.logits;
            else std::memcpy(h_logits.data(), tok.logits + (size_t) (T - 1) * n_vocab, (size_t) n_vocab * 4);
        }
        lap(tl.end);
        ++tok.steps;
        ++tl.steps;
    }
    // expert e of the m-th layer with experts, guessed: asked of the file if only that has it
    void tok_guessed(int m, int e, std::vector<std::pair<const void*, size_t>>& r) {
        const Layer& l = L[tok.moe[m]];
        const int x = m * n_expert + e;
        if (tok.where[x] != -1 || in_ram(l, e)) return;
        if (!incoming.on() || l.exp_file < 0) return tok_ask(m, e, r);
        if (incoming.find(x) >= 0) return;
        if (const int k = incoming_slot(l, m, e); k >= 0) {
            r.emplace_back(nullptr, (size_t) k);   // (a slot, gen_prefetch's threads ask for)
            ++tok.guessed;
        }
    }
    // the same expert, asked of the file unless it was lately
    void tok_ask(int m, int e, std::vector<std::pair<const void*, size_t>>& r) {
        unsigned& a = tok.asked[(size_t) m * n_expert + e];
        const bool lately = a != 0 && tok.seq - a < ASK_AGAIN;
        a = tok.seq;
        if (lately) return;
        const Layer& l = L[tok.moe[m]];
        in_file(l, e, r);
    }
    void tok_report() const {
        if (!prof || tok.steps == 0) return;
        for (int T = 1; T <= GRAPH_T; ++T)
            if (const auto& t = tok.t[T]; t.steps > 0) {
                const double k = 1e3 / t.steps;
                std::fprintf(stderr, "nemochonk: per step in graphs of %d token%s (%ld): start %.2f ms, launches %.2f, waits for the picks %.2f, "
                             "picks and CPU lane %.2f (%.1f rows), the next step's cache %.2f, logits %.2f\n", T, T > 1 ? "s" : "", t.steps,
                             k * t.start, k * t.launch, k * t.flag, k * t.cpu, (double) t.absent / t.steps, k * t.next, k * t.end);
            }
        for (int f = 0; f < 2; ++f)
            if (const auto& a = tok.lane[f]; a.n > 0)
                std::fprintf(stderr, "nemochonk: CPU lane, layers with %s: %.1f a step, %.0f us each, %.0f the longest, %.1f%% over %.0f us\n",
                             f ? "experts read from the file" : "every expert in RAM", (double) a.n / tok.steps, a.t / a.n * 1e6, a.most * 1e6,
                             100.0 * a.late / a.n, LANE_LATE * 1e6);
        if (tok.from_file > 0)
            std::fprintf(stderr, "nemochonk: experts read from the file: %.2f a step, %.2f of them there or on their way, %.2f guessed; "
                         "%.2f a step read as they left the VRAM\n", (double) tok.from_file / tok.steps, (double) tok.met / tok.steps,
                         (double) tok.guessed / tok.steps, (double) tok.on_way / tok.steps);
        store_report();
    }
