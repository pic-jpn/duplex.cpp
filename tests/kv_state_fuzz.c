// Property-based state transition & stress fuzzer for duplex.cpp.
// Exercises:
//   - 1000x consecutive Logit Probe + rollback loops
//   - Probe followed immediately by ASR LCP correction
//   - Random audio chunk drops, duplicate pushes, mid-turn memory_clear, fault recovery
//   - Interleaved 2-sequence random operation sequences across all 3 input modes
//     (AUDIO_STREAM, AUDIO_BATCH, TEXT_ONLY) and both kv_unified=0/1.

#include "duplex.h"
#include "mock_llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) {                                                                \
            fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #expr); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static uint32_t rng_next(uint32_t * state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void assert_kv_invariants(duplex_kv_handle * h, int32_t n_seq_max) {
    const int32_t ctx_seq = duplex_kv_get_n_ctx_seq(h);
    const int32_t n_ctx = duplex_kv_get_n_ctx(h);
    const int32_t kv_unified = duplex_kv_get_kv_unified(h);
    const int32_t total_occ = mock_engine_get_total_occupied_cells();

    for (int32_t s = 0; s < n_seq_max; ++s) {
        const int32_t pmax_api = duplex_kv_get_seq_pos_max(h, s);
        const int32_t pmax_raw = mock_engine_get_seq_pos_max(s);
        CHECK(pmax_api == pmax_raw);

        const int32_t pmin_api = duplex_kv_get_seq_pos_min(h, s);
        const int32_t pmin_raw = mock_engine_get_seq_pos_min(s);
        CHECK(pmin_api == pmin_raw);

        const int32_t next_pos = duplex_kv_get_seq_next_pos(h, s);
        CHECK(next_pos == (pmax_api < 0 ? 0 : pmax_api + 1));

        CHECK(mock_engine_seq_is_contiguous(s) == 1);

        const int32_t rem = duplex_kv_get_seq_remaining(h, s, next_pos);
        const int32_t temporal_rem = (next_pos < ctx_seq) ? (ctx_seq - next_pos) : 0;
        const int32_t pool_rem = kv_unified
                                     ? ((total_occ < n_ctx) ? (n_ctx - total_occ) : 0)
                                     : ((mock_engine_get_seq_cell_count(s) < ctx_seq)
                                            ? (ctx_seq - mock_engine_get_seq_cell_count(s))
                                            : 0);
        const int32_t expected_rem = (temporal_rem < pool_rem) ? temporal_rem : pool_rem;
        CHECK(rem == expected_rem);

        const int32_t st = duplex_kv_get_seq_state(h, s);
        CHECK(st == DUPLEX_KV_SEQ_IDLE || st == DUPLEX_KV_SEQ_AUDIO_ACTIVE || st == DUPLEX_KV_SEQ_TEXT_ACTIVE);
    }
}

static void test_probe_1000_iterations_and_asr_correction(void) {
    mock_engine_reset();
    char err[256] = {0};
    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = "mock.gguf";
    p.n_ctx = 512;
    p.n_batch = 64;
    p.n_seq_max = 2;
    p.swa_full = 1;
    duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
    CHECK(h != NULL);

    int32_t pos = duplex_kv_text_begin(h, 0, 0, "System: ready\nUser: ");
    CHECK(pos > 0);
    int32_t reused = 0, decoded = 0;
    pos = duplex_kv_text_sync(h, 0, "hello duplex world", -1, pos, &reused, &decoded);
    CHECK(pos > 0);
    const int32_t base_pos = pos;
    const int32_t base_cells = mock_engine_get_seq_cell_count(0);

    const int32_t probe_toks[3] = {12, 13, 14};
    const int32_t probe_ids[4] = {10, 11, 12, 13};
    float logits[4] = {0};

    for (int iter = 0; iter < 1000; ++iter) {
        int32_t p_after = duplex_kv_decode_tokens(h, probe_toks, 3, base_pos, 0, 1);
        CHECK(p_after == base_pos + 3);
        CHECK(duplex_kv_get_logits_subset(h, probe_ids, 4, logits) == 0);
        CHECK(duplex_kv_seq_rm(h, 0, base_pos, -1) == 1);
        CHECK(duplex_kv_get_seq_next_pos(h, 0) == base_pos);
        CHECK(mock_engine_get_seq_cell_count(0) == base_cells);
    }

    // Probe WITHOUT manual seq_rm followed immediately by ASR correction via text_sync
    int32_t p_probe = duplex_kv_decode_tokens(h, probe_toks, 3, base_pos, 0, 1);
    CHECK(p_probe == base_pos + 3);
    int32_t p_corr = duplex_kv_text_sync(h, 0, "hello duplex corrected", -1, p_probe, &reused, &decoded);
    CHECK(p_corr > 0 && reused >= 12 && decoded > 0);
    assert_kv_invariants(h, 2);

    duplex_kv_text_end(h, 0);
    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_context_count() == 0);
    printf("[PASS] test_probe_1000_iterations_and_asr_correction\n");
}

static void run_property_fuzz_scenario(const char * label, int32_t support_audio, int32_t support_stream,
                                       int32_t kv_unified, uint32_t seed) {
    mock_engine_reset();
    mock_engine_config cfg = mock_engine_default_config();
    cfg.support_audio = support_audio;
    cfg.support_audio_stream = support_stream;
    cfg.support_vision = 1;
    mock_engine_set_config(&cfg);

    char err[256] = {0};
    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = "mock.gguf";
    p.mmproj_path = (support_audio || cfg.support_vision) ? "mock-mmproj.gguf" : NULL;
    p.n_ctx = 256;
    p.n_batch = 32;
    p.n_seq_max = 2;
    p.swa_full = 1;
    p.kv_unified = kv_unified;
    p.max_audio_batch_sec = 4;

    duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
    CHECK(h != NULL);

    uint32_t rng = seed;
    uint8_t snap_buf[2][4096];
    size_t snap_len[2] = {0, 0};
    float pcm_buf[4800] = {0};
    uint8_t rgb_buf[8 * 8 * 3] = {0};

    const char * phrases[8] = {
        "",
        "hi",
        "hello world",
        "hello world today",
        "hello there",
        "testing partial rollback",
        "testing partial correction",
        "a very long phrase to exercise capacity and multi chunk behavior across sequences"
    };

    for (int step = 0; step < 1200; ++step) {
        const int32_t s = (int32_t) (rng_next(&rng) & 1u);
        const int32_t cur_pos = duplex_kv_get_seq_next_pos(h, s);
        const uint32_t op = rng_next(&rng) % 14u;

        // Occasional fault injection (~3%)
        if ((rng_next(&rng) % 37u) == 0u) {
            mock_engine_fail_decode_after((int32_t) (rng_next(&rng) % 2u));
        }

        switch (op) {
            case 0: { // audio_begin
                duplex_kv_audio_begin(h, s, cur_pos, 240, "U:");
                break;
            }
            case 1: { // audio_push_and_sync (including 0-sample drops and duplicates)
                const int32_t ns = (int32_t) ((rng_next(&rng) % 4u) * 1600u);
                int32_t rows = 0;
                duplex_kv_audio_push_and_sync(h, s, pcm_buf, ns, cur_pos, &rows);
                break;
            }
            case 2: { // audio_flush
                int32_t rows = 0;
                const int32_t end_s = (int32_t) (rng_next(&rng) & 1u);
                duplex_kv_audio_flush(h, s, end_s, cur_pos, &rows);
                break;
            }
            case 3: { // audio_end
                duplex_kv_audio_end(h, s);
                break;
            }
            case 4: { // text_begin
                duplex_kv_text_begin(h, s, cur_pos, "T:");
                break;
            }
            case 5: { // text_sync
                const char * txt = phrases[rng_next(&rng) % 8u];
                int32_t reused = 0, decoded = 0;
                duplex_kv_text_sync(h, s, txt, -1, cur_pos, &reused, &decoded);
                break;
            }
            case 6: { // text_end
                duplex_kv_text_end(h, s);
                break;
            }
            case 7: { // decode + optional logit probe + rollback
                int32_t toks[4] = {15, 16, 17, 18};
                const int32_t nt = 1 + (int32_t) (rng_next(&rng) % 4u);
                const int32_t need_logit = (int32_t) (rng_next(&rng) & 1u);
                int32_t np = duplex_kv_decode_tokens(h, toks, nt, cur_pos, s, need_logit);
                if (np > cur_pos && need_logit) {
                    int32_t ids[2] = {10, 20};
                    float out_l[2] = {0};
                    CHECK(duplex_kv_get_logits_subset(h, ids, 2, out_l) == 0);
                    int32_t sampled = duplex_kv_sample_next_seq(h, s, 0.7f, 8, 123 + (uint32_t) s);
                    CHECK(sampled >= 0);
                    if ((rng_next(&rng) & 1u) != 0u) {
                        CHECK(duplex_kv_seq_rm(h, s, cur_pos, -1) == 1);
                    }
                }
                break;
            }
            case 8: { // seq_rm suffix
                if (cur_pos > 0) {
                    const int32_t cut = (int32_t) (rng_next(&rng) % (uint32_t) cur_pos);
                    CHECK(duplex_kv_seq_rm(h, s, cut, -1) == 1);
                }
                break;
            }
            case 9: { // image_rgb
                duplex_kv_image_rgb(h, s, cur_pos, rgb_buf, 8, 8);
                break;
            }
            case 10: { // state_seq_save
                const size_t req = duplex_kv_state_seq_size(h, s);
                if (req > 0 && req <= sizeof(snap_buf[s])) {
                    snap_len[s] = duplex_kv_state_seq_save(h, s, snap_buf[s], sizeof(snap_buf[s]));
                }
                break;
            }
            case 11: { // state_seq_load
                if (snap_len[s] > 0) {
                    duplex_kv_state_seq_load(h, s, snap_buf[s], snap_len[s]);
                }
                break;
            }
            case 12: { // memory_clear (rare)
                if ((rng_next(&rng) % 6u) == 0u) {
                    duplex_kv_memory_clear(h);
                }
                break;
            }
            default: { // sampler_reset
                CHECK(duplex_kv_sampler_reset(h, s) == 0);
                break;
            }
        }

        // Clear any armed fault before checking invariants
        mock_engine_fail_decode_after(-1);
        assert_kv_invariants(h, 2);
    }

    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_context_count() == 0);
    CHECK(mock_engine_get_active_sampler_count() == 0);
    CHECK(mock_engine_get_active_audio_stream_count() == 0);
    printf("[PASS] property_fuzz: %s (1200 steps)\n", label);
}

int main(void) {
    test_probe_1000_iterations_and_asr_correction();
    run_property_fuzz_scenario("AUDIO_STREAM + partitioned", 1, 1, 0, 0x11112222u);
    run_property_fuzz_scenario("AUDIO_STREAM + kv_unified",  1, 1, 1, 0x22223333u);
    run_property_fuzz_scenario("AUDIO_BATCH  + partitioned", 1, 0, 0, 0x33334444u);
    run_property_fuzz_scenario("AUDIO_BATCH  + kv_unified",  1, 0, 1, 0x44445555u);
    run_property_fuzz_scenario("TEXT_ONLY    + partitioned", 0, 0, 0, 0x55556666u);
    run_property_fuzz_scenario("TEXT_ONLY    + kv_unified",  0, 0, 1, 0x66667777u);
    printf("ALL KV STATE FUZZ TESTS PASSED.\n");
    return 0;
}
