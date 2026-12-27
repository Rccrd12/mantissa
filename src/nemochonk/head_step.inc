// head_step.inc - the MTP head's guess by one CUDA graph (members of Engine, included by nemochonk_main.cu after
// token_step.inc, whose kernels and whose way with the CPU's experts it uses).
//
// mtp_step makes the same guess in some sixty launches, and its experts wait for its attention: 2.7 ms on a laptop, a
// fifth of a token.  Here the picks come before the attention, as in a token's own graphs, and the lane computes them
// meanwhile; with NEMO_MTP_EXPERTS=0 nothing of the head's is the CPU's.  The sums are in another order: a guess may
// differ in its last bits, which only says what the trunk checks.
//
//   NEMO_HEAD_GRAPH=0/1   (on with NEMO_STEP's path)

    struct {
        bool on = false;
        nemo::TokIn *in = nullptr, *d_in = nullptr;
        float *rows = nullptr, *d_rows = nullptr;                       // [GRAPH_T][E] the tokens' rows
        nemo::TokPub *pub = nullptr, *d_pub = nullptr;
        volatile unsigned *flags = nullptr, *d_flags = nullptr;         // [GO, HELD, DONE] FLAG apart
        float *logits = nullptr, *d_logits = nullptr;                   // [mtp_vocab]
        nemo::TokRow* row = nullptr;                                    // on the GPU, from here on: [GRAPH_T]
        int *tab = nullptr, *share = nullptr;                           // (every expert absent, none the GPU's to bring in)
        float *bias = nullptr, *wts = nullptr, *ones = nullptr;
        const unsigned char** at = nullptr;
        float* h = nullptr;                                             // [GRAPH_T + 3][E] the rows' projection, then what the last one adds
        cudaGraphExec_t graphs[5][2] = {};                              // [rows][the attention reads the indexer's positions only]
        unsigned seq = 0;
        int compared = 0;                                               // NEMO_PROFILE: the first guesses, made by mtp_step too
    } hd;
    enum { HD_GO, HD_HELD, HD_DONE };
    static constexpr int HD_COMPARE = 8;
    int m_out_row = 0;              // the row of m_out the last guess's output is in
    const float* dlog = nullptr;    // its logits over the first mtp_vocab rows

    void head_init() {
        if (!mtp || !tok.on || !lane || !attn_idx || !env_on("NEMO_HEAD_GRAPH", true)) return;
        const Layer& l = L[mtp_li];
        if (l.n_ff_exp != L[tok.moe[0]].n_ff_exp || l.up_signs || l.dn_signs) return;
        mapped(hd.in, hd.d_in, 1);
        mapped(hd.rows, hd.d_rows, (size_t) GRAPH_T * E);
        mapped(hd.pub, hd.d_pub, 1);
        mapped(hd.flags, hd.d_flags, 3 * FLAG);
        mapped(hd.logits, hd.d_logits, std::min(mtp_vocab, n_vocab));
        CK(cudaMalloc(&hd.row, GRAPH_T * sizeof(nemo::TokRow)));
        CK(cudaMalloc(&hd.tab, (size_t) n_expert * 4));
        CK(cudaMemset(hd.tab, 0xff, (size_t) n_expert * 4));
        CK(cudaMalloc(&hd.share, nemo::TOK_LAYERS * sizeof(int)));
        CK(cudaMalloc(&hd.at, nemo::TOK_USED * sizeof(void*)));
        hd.bias = dalloc(n_expert);
        CK(cudaMemcpy(hd.bias, l.bias.data(), (size_t) n_expert * 4, cudaMemcpyHostToDevice));
        hd.wts = dalloc(nemo::TOK_USED);
        hd.ones = dalloc(4);
        const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        CK(cudaMemcpy(hd.ones, ones, sizeof(ones), cudaMemcpyHostToDevice));
        hd.h = dalloc((size_t) (GRAPH_T + 3) * E);
        hd.on = true;
    }
    // rms(the sum of n rows of E from x on, one after another) * norm
    void head_read(const float* x, int n, const float* norm, float* y, int T = 1) {
        nemo::pdl_go(nemo::k_tok_read, T, 1024, 0, s, x, n, E, hd.ones, norm, y, eps);
    }
    // the kernels for T rows of m_hin and the guess after the last
    void head_slice(int T, bool sel) {
        Layer& l = L[mtp_li];
        const int used = mtp_used, nv = std::min(mtp_vocab, n_vocab);
        float *h = hd.h + (size_t) (T - 1) * E, *last = x_b + (size_t) (T - 1) * E;   // (the last row's)
        const nemo::TokRow* row = hd.row + T - 1;
        nemo::trunk_spare(0);
        nemo::pdl_go(nemo::k_tok_begin, nblk((long) T * E), TB, 0, s, hd.d_in, hd.d_rows, tok.d_delta, hd.row, hd.tab, hd.share, m_e, T,
                     1, E);
        nemo::pdl_go(k_rms_rows, T, TB, 0, s, m_e, l.enorm, m_cat, E, eps, (size_t) 2 * E);
        nemo::pdl_go(k_rms_rows, T, TB, 0, s, m_hin, l.hnorm, m_cat + E, E, eps, (size_t) 2 * E);
        lin({{&l.eh_proj, hd.h}}, m_cat, T);
        if (used > 0) {
            head_read(h, 1, l.pre_exp_norm, sc_b);
            tok_route(l.router, 1);
            lin({{&l.lat_down, lat_b}}, sc_b, 1);
            nemo::pdl_go(nemo::k_tok_pick, 1, 256, 0, s, bq, hd.bias, hd.tab, nullptr, nullptr, hd.share, nullptr, 0, nullptr, hd.at,
                         nullptr, hd.wts, n_expert, used, w_scale, (int) w_norm, (int) bias_on_logits, row, lat_b, latent, tok.d_lat,
                         hd.d_pub);
        }
        head_read(hd.h, 1, l.attn_norm, x_b, T);
        if (T == 1) {
            lin({{&l.q, bq}, {&l.k, bk}, {&l.v, bv}, {&l.ik, ba}}, x_b, 1);
        } else {
            lin({{&l.k, bk}, {&l.v, bv}, {&l.ik, ba}}, x_b, T);
            lin({{&l.q, bq}}, last, 1);
        }
        nemo::pdl_go(nemo::k_tok_keys, T, 256, 0, s, bk, bv, ba, l.ik_norm, l.ik_norm_b, ln_eps, l.Kc, l.Vc, l.IKc, hd.row);
        if (sel) {
            lin({{&l.iproj, bg}}, last, 1);
            nemo::pdl_go(k_layernorm, dim3(1, 1), TB, 0, s, last, l.iq_norm, l.iq_norm_b, bk, E, ln_eps, E, E);
            lin({{&l.iq_b, bv}}, bk, 1);
            constexpr int blocks = 72;
            nemo::pdl_go(nemo::k_tok_scores, dim3(blocks, 1), 256, 0, s, bv, l.IKc, bg, 1.0f / std::sqrt((float) (idx_dim * idx_heads)),
                         tok.sc, tok.sc_row, row, blocks);
            nemo::pdl_go(nemo::k_tok_topk, 1, 256, 0, s, tok.sc, tok.sc_row, tok.idx, idx_top_k, row, 0);
        }
        nemo::pdl_go(nemo::k_tok_attn, dim3(nemo::TOK_SPLITS, 1), 512, 0, s, bq, l.Kc, l.Vc, sel ? tok.idx : nullptr, idx_top_k, tok.po,
                     tok.pm, row);
        nemo::pdl_go(nemo::k_tok_merge, dim3(16, 1), 256, 0, s, tok.po, tok.pm, bo);
        lin({{&l.o, h + E}}, bo, 1);
        head_read(h, 2, l.ffn_norm, y_b);
        lin({{&l.sh_up, bup}}, y_b, 1);
        lin({{&l.sh_down, h + 2 * E}}, bup, 1, true);
        if (used > 0) {
            nemo::pdl_go(nemo::k_tok_sum, 1, 256, 0, s, row, hd.d_flags + HD_GO * FLAG, hd.d_flags + HD_HELD * FLAG, tok.d_src, tok.e_dn,
                         tok.d_yh, hd.wts, l.routed_norm, acc_b, used, latent, eps);
            lin({{&l.lat_up, h + 3 * E}}, acc_b, 1);
        }
        head_read(h, used > 0 ? 4 : 3, l.head_norm, m_out);
        head_lin(m_out, logits, 1, nv);
        nemo::pdl_go(nemo::k_tok_to_host, nblk((nv + 3) / 4), TB, 0, s, logits, hd.d_logits, nv);
        nemo::pdl_go(nemo::k_tok_flag, 1, 1, 0, s, hd.row, hd.d_flags + HD_DONE * FLAG);
    }
    // mtp_step's guess, for the T (at most GRAPH_T) rows at the start of m_hin
    void head_step(const int* toks, int T, int q0) {
        const Layer& l = L[mtp_li];
        const bool sel = q0 + T > idx_top_k;
        cudaGraphExec_t& ge = hd.graphs[T][sel];
        if (!ge) {
            cudaGraph_t gr = nullptr;
            CK(cudaStreamSynchronize(s));
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            head_slice(T, sel);
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGetLastError());
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphDestroy(gr));
        }
        input_rows(toks, T, q0 + 1, hd.rows, E);
        const unsigned seq = ++hd.seq ? hd.seq : ++hd.seq;   // (0: the flags as they are made)
        hd.in->pos = q0;
        hd.in->seq = seq;
        tok_launch(ge);
        if (mtp_used > 0) {
            tok_wait(&hd.pub->flag, seq);
            LaneJob jobs[nemo::TOK_USED];
            std::vector<std::pair<const void*, size_t>> r;
            for (int i = 0; i < mtp_used; ++i) {
                const int e = hd.pub->ids[i];
                jobs[i] = {e, 1, {}, {i}, l.host_up + (size_t) e * l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes};
                tok.src[i] = i;
                in_file(l, e, r);
            }
            gen_prefetch(std::move(r));
            lane_step(l, jobs, mtp_used, mtp_used);
            cpu_experts += mtp_used;
            std::atomic_thread_fence(std::memory_order_release);
            hd.flags[HD_GO * FLAG] = seq;
        }
        tok_wait(hd.flags + HD_DONE * FLAG, seq);
        dlog = hd.logits;
        m_out_row = 0;
    }
    // the guess after T rows at hin, by the graph where there is one
    bool head_guess(const int* toks, const float* hin, int T, int q0) {
        if (!hd.on) return false;
        const int nv = std::min(mtp_vocab, n_vocab);
        std::vector<float> same;
        if (prof && hd.compared < HD_COMPARE) {
            mtp_layers(toks, hin, T, q0, true);
            same.assign(dlog, dlog + nv);
        }
        // (more rows than a graph has: their keys and values first, only the last one's output is read)
        const int before = T > GRAPH_T ? T - 1 : 0;
        if (before > 0) mtp_layers(toks, hin, before, q0, false);
        const float* from = hin + (size_t) before * E;
        if (from != m_hin) CK(cudaMemcpyAsync(m_hin, from, (size_t) (T - before) * E * 4, cudaMemcpyDeviceToDevice, s));
        head_step(toks + before, T - before, q0 + before);
        if (same.empty()) return true;
        double most = 0;
        for (int i = 0; i < nv; ++i)
            if (std::isfinite(same[i]) && std::isfinite(dlog[i])) most = std::max(most, (double) std::fabs(same[i] - dlog[i]));   // (two passes: -inf)
        const int a = (int) (std::max_element(same.begin(), same.end()) - same.begin()), b = (int) (std::max_element(dlog, dlog + nv) - dlog);
        std::fprintf(stderr, "nemochonk: the head's guess by its graph: %d, layer by layer: %d; logits %.3g apart at most (%d rows)\n", b, a, most, T);
        ++hd.compared;
        return true;
    }
