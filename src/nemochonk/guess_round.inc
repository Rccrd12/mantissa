// guess_round.inc - a step with guesses of mantissa-nemochonk sized by what they are worth (members of Engine, included by
// nemochonk_main.cu; guess_policy.hpp decides).
//
//   NEMO_SPEC=0/1    this, or two guesses of the MTP head kept above a fixed chance (mtp_round's; on with NEMO_STEP's path)
//   NEMO_COPIES=0/1  guesses copied from the text so far too: where its last tokens were there before, the ones that
//                    followed them.  They cost no step of the head, and with NEMO_STEP's path they don't need one (on with
//                    NEMO_SPEC=1)

    bool spec = false;
    nemo::GuessPolicy policy;
    std::unique_ptr<strata::spec::SuffixDrafter> copies;
    std::vector<int> ends;                             // (the tokens that end an answer)
    long copy_rounds = 0, copied = 0, copies_kept = 0, head_rounds = 0, head_checked = 0, head_kept = 0;
    double head_ms = 0;
    void guess_init() {
        static_assert(GRAPH_T <= nemo::GuessPolicy::kRows);
        spec = env_on("NEMO_SPEC", step_on) && (mtp || tok.on);
        if (!mtp) policy.headless();
        if (spec && env_on("NEMO_COPIES", true))
            copies = std::make_unique<strata::spec::SuffixDrafter>(3, 64, (size_t) max_ctx + 4096);
    }
    // whether a step may check guesses: the MTP head's, or only copies, which the graphs' steps check
    bool guesses() const { return mtp || (copies && tok_ready(1)); }
    // an answer starts after these tokens (a picture's are below 0)
    void guess_start(const int* toks, size_t n, const std::vector<int>& eos) {
        ends = eos;
        if (!copies) return;
        copies->reset();
        copies->append(toks, n);
    }
    // up to most tokens that followed the text's last ones the time before, up to the end of an answer
    int copy_guesses(int most, int* d, int& match) {
        const int n = copies->propose(most, d);
        match = copies->last_match();
        for (int i = 0; i < n; ++i)
            if (d[i] < 0 || d[i] >= n_vocab || std::find(ends.begin(), ends.end(), d[i]) != ends.end()) return i;
        return n;
    }

    // mtp_round with the guesses the policy finds worth it: copies, the head's, or none
    std::vector<int> guess_round(int a, int P, const std::function<int(const float*)>& pick) {
        if (mtp && (pend_n == 0 || pend_pos + pend_n != P)) die("the MTP head is behind the trunk");
        const double t0 = now_s();
        // (none while the RAM still fills and the lane waits for the disk: a guess asks it for experts of its own)
        const bool filling = store.filling > 0 && store.asks > 8.0;
        const int most = filling ? 0 : std::min(GRAPH_T - 1, max_ctx - P - 1);
        int d[GRAPH_T] = {a}, k = 0, match = 0, asked = 0;   // (d: a, then its guesses; asked: the head's)
        float conf[GRAPH_T] = {};
        const bool text = copies && copies->size() == (size_t) P;
        if (text) {
            copies->append(a);
            if (most > 0) k = policy.copied(copy_guesses(most, d + 1, match), match);
        }
        const bool by_copy = k > 0, by_head = !by_copy && most > 0 && policy.head();
        const int room = std::min(TMAX, GRAPH_T + MTP_REST_ROWS);
        if (by_head || (mtp && pend_n + k + 1 > room)) {   // (the head reads the rows it hasn't yet, and guesses if asked)
            pend_tok.push_back(a);
            mtp_step(pend_tok.data(), m_hin, pend_n, pend_pos, by_head);
            if (by_head) {
                int n = 0;
                double t = t0;
                for (;;) {
                    d[n + 1] = guess_of(conf[n], n);
                    const double now = now_s();
                    policy.head_took(n, conf[n], (now - t) * 1e3);
                    t = now;
                    if (++n >= most || !policy.another(conf, n)) break;
                    CK(cudaMemcpyAsync(m_hin, m_out + (size_t) m_out_row * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
                    mtp_step(d + n, m_hin, 1, P - 1 + n, true);
                }
                k = policy.checked(conf, asked = n);
                if (k == 0) ++mtp_skipped;
            }
            pend_pos = P;
            pend_n = 0;
            pend_tok.clear();
        } else if (mtp) {
            pend_tok.push_back(a);
        }
        const double t1 = now_s();
        step_batch(d, k + 1, P, true, true);
        const double t2 = now_s();
        std::vector<int> out;
        int kept = 0;
        for (;; ++kept) {
            out.push_back(pick(all_at + (size_t) kept * n_vocab));
            if (kept == k || out.back() != d[kept + 1]) break;
        }
        if (!filling) policy.step_took(k + 1, (t2 - t1) * 1e3, (t2 - t0) * 1e3, kept + 1);
        if (by_head) {
            policy.head_held(conf, k, kept, (t2 - t0) * 1e3);
            if (kept == k && k < asked) policy.head_unchecked(conf[k], out.back() == d[k + 1]);
            ++head_rounds;
            head_ms += (t1 - t0) * 1e3;
            head_checked += k;
            head_kept += kept;
        }
        if (by_copy) {
            policy.copies_held(k, kept, match);
            ++copy_rounds;
            copied += k;
            copies_kept += kept;
        }
        if (text) copies->append(d + 1, (size_t) kept);
        ++mtp_rounds;
        mtp_rested += !by_head && !by_copy;
        mtp_drafted += k;
        mtp_accepted += kept;
        if (kept < k) mtp_rewind(kept);
        pos = P + kept + 1;
        if (!mtp) return out;
        // (the outputs at P .. P + kept: the head's next rows, with the tokens after them)
        CK(cudaMemcpyAsync(m_hin + (size_t) pend_n * E, hid_b, (size_t) (kept + 1) * E * 4, cudaMemcpyDeviceToDevice, s));
        pend_tok.insert(pend_tok.end(), d + 1, d + 1 + kept);
        pend_n += kept + 1;
        return out;
    }
    void guess_report() const {
        if (spec && mtp_rounds > 0)
            std::fprintf(stderr, "nemochonk: guesses %s; of %ld steps %ld with copies, %ld of %ld kept, and %ld with the head's, %ld of %ld "
                         "kept, %.1f ms each before the step\n", policy.text().c_str(), mtp_rounds, copy_rounds, copies_kept, copied, head_rounds,
                         head_kept, head_checked, head_ms / std::max(1l, head_rounds));
    }
