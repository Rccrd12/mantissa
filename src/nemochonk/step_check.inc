// step_check.inc - token_step.inc's graphs on a card nobody has run them on, an RTX 20 or 40 (members of Engine, included by
// nemochonk_main.cu after guess_round.inc).
//
// They are twice as fast on the cards they were measured on, so they are on there too, and the first start with --serve
// checks them: 20 tokens written a launch at a time, as before, then the same by the graphs, one to four at a time.  The same
// words have to come out, in time.  Where they don't, or CUDA gives an error, then or in an answer, the note beside
// NEMO_PICKS (step_note.hpp) says so, and this card goes a launch at a time until the engine or the driver changes.  Before
// READY the server starts the engine again at once (AGAIN), so the model still loads.
//
//   NEMO_STEP=try    the same check on any card

    bool step_first = false;   // (this start runs them on such a card)

    void step_check() {
        step_phase = step_first && tok.on ? STEP_RUN : STEP_NONE;
        if (step_phase == STEP_NONE || step_note.good()) return;
        step_note.begin();
        step_phase = STEP_CHECK;
        constexpr int N = 20, MOST_WRONG = 1;   // (two words as likely may come out either way: the CPU rounds otherwise)
        static_assert(GRAPH_T == 4);
        const bool many = guesses();
        const std::vector<int> rows = many ? std::vector<int>{1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 1, 1, 1} : std::vector<int>(N, 1);
        const std::vector<uint32_t> counted = seen;   // (the experts of real answers)
        int bos = 1;
        if (const strata::MetaValue* v = g->get("tokenizer.ggml.bos_token_id")) bos = (int) v->num();

        reset();
        tok.on = false;
        std::vector<int> text = {bos};
        std::vector<std::vector<float>> want;
        const double t0 = now_s();
        for (int p = 0; p < N; ++p) {
            step(text[p], p, true);
            want.push_back(h_logits);
            text.push_back(g4cpu::peak(h_logits.data(), n_vocab));
        }
        const double before = now_s() - t0;
        reset();
        tok.on = true;

        std::mutex m;
        std::condition_variable cv;
        bool over = false;
        std::thread watch([&] {   // (a wait for the GPU has no end of its own)
            std::unique_lock<std::mutex> lk(m);
            if (cv.wait_for(lk, std::chrono::duration<double>(30.0 + 10.0 * before), [&] { return over; })) return;
            for (size_t i = 0; i < tok.moe.size(); ++i) tok.go[i * FLAG] = tok.seq;   // (the graphs that wait for the host)
            step_gone("the graphs did not end");
            std::_Exit(3);
        });
        const auto same = [&](const float* a, const float* b) {
            const int x = g4cpu::peak(a, n_vocab), y = g4cpu::peak(b, n_vocab);
            return std::isfinite(a[x]) && std::isfinite(b[y]) && (x == y || (a[x] - a[y] <= 1.0f && b[y] - b[x] <= 1.0f));
        };
        int wrong = 0, p = 0;
        const double t1 = now_s();
        for (int T : rows) {
            step_batch(text.data() + p, T, p, true, true);
            for (int j = 0; j < T; ++j) wrong += !same(want[p + j].data(), all_at + (size_t) j * n_vocab);
            p += T;
        }
        const double graphs = now_s() - t1;
        {
            std::lock_guard<std::mutex> lk(m);
            over = true;
        }
        cv.notify_one();
        watch.join();
        if (wrong > MOST_WRONG) {
            step_gone(std::to_string(wrong) + " of " + std::to_string(N) + " words were not the same in graphs");
            std::_Exit(3);
        }
        step_phase = STEP_RUN;
        step_note.say("yes");
        reset();
        seen = counted;
        std::fprintf(stderr, "nemochonk: a token in graphs, never measured on this generation of cards: %d of %d words the same as a launch "
                     "at a time (%.2f s against %.2f, the first ones of each)\n", N - wrong, N, graphs, before);
    }
