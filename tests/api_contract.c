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

static duplex_kv_handle * create_mock_handle(int32_t n_ctx, int32_t n_batch, int32_t n_seq_max,
                                             int32_t kv_unified, int32_t with_mmproj, int32_t verbose) {
    char err[256] = {0};
    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = "mock.gguf";
    p.mmproj_path = with_mmproj ? "mock-mmproj.gguf" : NULL;
    p.n_ctx = n_ctx;
    p.n_batch = n_batch;
    p.n_seq_max = n_seq_max;
    p.kv_unified = kv_unified;
    p.swa_full = 1;
    p.verbose = verbose;
    duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
    if (!h) {
        fprintf(stderr, "create_mock_handle failed: %s\n", err);
    }
    return h;
}

static void test_global_log_isolation(void) {
    mock_engine_reset();
    CHECK(mock_engine_get_llama_log_set_count() == 0);
    CHECK(mock_engine_get_mtmd_log_set_count() == 0);

    duplex_kv_handle * h1 = create_mock_handle(256, 64, 2, 0, 1, 0);
    duplex_kv_handle * h2 = create_mock_handle(256, 64, 2, 0, 1, 1);
    CHECK(h1 != NULL && h2 != NULL);

    // Handle creation must NEVER mutate process-global log callbacks
    CHECK(mock_engine_get_llama_log_set_count() == 0);
    CHECK(mock_engine_get_mtmd_log_set_count() == 0);

    // Explicit process-wide API mutates callbacks on demand
    duplex_kv_set_global_log_enabled(0);
    CHECK(mock_engine_get_llama_log_set_count() == 1);
    CHECK(mock_engine_get_mtmd_log_set_count() == 1);
    duplex_kv_set_global_log_enabled(1);
    CHECK(mock_engine_get_llama_log_set_count() == 2);
    CHECK(mock_engine_get_mtmd_log_set_count() == 2);

    duplex_kv_destroy(h2);
    duplex_kv_destroy(h1);
    CHECK(mock_engine_get_active_context_count() == 0);
    printf("[PASS] test_global_log_isolation\n");
}

static void test_unified_error_and_state_model(void) {
    mock_engine_reset();
    duplex_kv_handle * h = create_mock_handle(256, 64, 2, 0, 1, 0);
    CHECK(h != NULL);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_OK);
    CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_IDLE);
    CHECK(duplex_kv_get_seq_state(h, 1) == DUPLEX_KV_SEQ_IDLE);
    CHECK(duplex_kv_get_seq_state(h, 2) == DUPLEX_KV_SEQ_INVALID);
    CHECK(duplex_kv_get_seq_next_pos(h, 0) == 0);

    // void APIs report unified error on invalid seq_id
    duplex_kv_audio_end(h, 99);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);
    CHECK(strlen(duplex_kv_get_last_error_message(h)) > 0);
    duplex_kv_clear_last_error(h);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_OK);

    duplex_kv_text_end(h, -1);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);

    // Audio turn state transitions & mutual exclusion
    int32_t pos = duplex_kv_audio_begin(h, 0, 0, 240, "User:<|audio>");
    CHECK(pos == 5); // "<|audio>" deduplicated
    CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_AUDIO_ACTIVE);
    CHECK(duplex_kv_get_seq_next_pos(h, 0) == 5);

    // Text begin and image_rgb must be rejected with INVALID_STATE during audio turn
    CHECK(duplex_kv_text_begin(h, 0, pos, "x") < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_STATE);

    uint8_t rgb[4 * 4 * 3] = {0};
    CHECK(duplex_kv_image_rgb(h, 0, pos, rgb, 4, 4) < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_STATE);

    // Invalid current_pos (< stream_start_pos) must be rejected
    float pcm[3840] = {0};
    int32_t rows = 0;
    CHECK(duplex_kv_audio_push_and_sync(h, 0, pcm, 3840, pos - 1, &rows) == -1);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);

    // Valid push + end_stream flush closes stream for further push/flush
    pos = duplex_kv_audio_push_and_sync(h, 0, pcm, 3840, pos, &rows);
    CHECK(pos > 5 && rows > 0);
    pos = duplex_kv_audio_flush(h, 0, 1, pos, &rows);
    CHECK(pos > 5);
    CHECK(duplex_kv_audio_push_and_sync(h, 0, pcm, 3840, pos, &rows) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_STATE);
    CHECK(duplex_kv_audio_flush(h, 0, 0, pos, &rows) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_STATE);

    duplex_kv_audio_end(h, 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_OK);
    CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_IDLE);

    // Text turn state transitions & position guard
    int32_t tpos = duplex_kv_text_begin(h, 1, 0, "U:");
    CHECK(tpos == 2);
    CHECK(duplex_kv_get_seq_state(h, 1) == DUPLEX_KV_SEQ_TEXT_ACTIVE);
    CHECK(duplex_kv_audio_begin(h, 1, tpos, 240, "") < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_STATE);

    int32_t reused = 0, decoded = 0;
    CHECK(duplex_kv_text_sync(h, 1, "abc", 3, tpos - 1, &reused, &decoded) == -1);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);

    tpos = duplex_kv_text_sync(h, 1, "hello", 5, tpos, &reused, &decoded);
    CHECK(tpos == 7 && reused == 0 && decoded == 5);

    // seq_rm wiping prefix returns sequence to IDLE
    CHECK(duplex_kv_seq_rm(h, 1, 0, -1) == 1);
    CHECK(duplex_kv_get_seq_state(h, 1) == DUPLEX_KV_SEQ_IDLE);

    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_context_count() == 0);
    CHECK(mock_engine_get_active_audio_stream_count() == 0);
    printf("[PASS] test_unified_error_and_state_model\n");
}

static void test_per_sequence_sampler_independence(void) {
    mock_engine_reset();
    duplex_kv_handle * h = create_mock_handle(256, 64, 2, 0, 0, 0);
    CHECK(h != NULL);

    int32_t tok = 15;
    CHECK(duplex_kv_decode_tokens(h, &tok, 1, 0, 0, 1) == 1);

    // Logits belong to seq 0: sampling seq 1 must be rejected (prevents cross-seq logit mixup)
    CHECK(duplex_kv_sample_next_seq(h, 1, 0.8f, 16, 42) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_NO_LOGITS);
    int32_t b_id = 10;
    float b_val = -10.0f;
    CHECK(duplex_kv_sample_next_biased_seq(h, 1, 0.8f, 16, 42, &b_id, &b_val, 1) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_NO_LOGITS);

    // Advance seq 0 sampler multiple times with seed=42
    int32_t s0_first = duplex_kv_sample_next_seq(h, 0, 0.8f, 16, 42);
    int32_t s0_second = duplex_kv_sample_next_seq(h, 0, 0.8f, 16, 42);
    int32_t s0_third = duplex_kv_sample_next_seq(h, 0, 0.8f, 16, 42);
    CHECK(s0_first >= 0 && s0_second >= 0 && s0_third >= 0);

    // Now decode identical token on seq 1 -> logits now belong to seq 1, NOT seq 0
    CHECK(duplex_kv_decode_tokens(h, &tok, 1, 0, 1, 1) == 1);
    CHECK(duplex_kv_sample_next_seq(h, 0, 0.8f, 16, 42) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_NO_LOGITS);
    CHECK(duplex_kv_sample_next_biased_seq(h, 0, 0.8f, 16, 42, &b_id, &b_val, 1) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_NO_LOGITS);

    // seq 1 with the same seed=42 must have completely independent RNG state
    int32_t s1_first = duplex_kv_sample_next_seq(h, 1, 0.8f, 16, 42);
    int32_t s1_second = duplex_kv_sample_next_seq(h, 1, 0.8f, 16, 42);
    CHECK(s1_first == s0_first);
    CHECK(s1_second == s0_second);

    // Resetting seq 0 reproduces seq 0's sequence after re-decoding on seq 0, without disturbing seq 1
    CHECK(duplex_kv_sampler_reset(h, 0) == 0);
    CHECK(duplex_kv_decode_tokens(h, &tok, 1, 1, 0, 1) == 2);
    CHECK(duplex_kv_sample_next_seq(h, 0, 0.8f, 16, 42) == s0_first);
    CHECK(duplex_kv_decode_tokens(h, &tok, 1, 1, 1, 1) == 2);
    CHECK(duplex_kv_sample_next_seq(h, 1, 0.8f, 16, 42) == s0_third);

    // Rolling back seq 1 invalidates seq 1's logits
    CHECK(duplex_kv_seq_rm(h, 1, 1, -1) == 1);
    CHECK(duplex_kv_sample_next_seq(h, 1, 0.8f, 16, 42) == -2);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_NO_LOGITS);

    // Invalid seq_id rejected
    CHECK(duplex_kv_sample_next_seq(h, 5, 0.8f, 16, 42) == -1);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);
    CHECK(duplex_kv_sampler_reset(h, 5) < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_INVALID_ARG);

    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_sampler_count() == 0);
    printf("[PASS] test_per_sequence_sampler_independence\n");
}

static void test_fault_injection_and_kv_unified_safety(void) {
    mock_engine_reset();
    duplex_kv_handle * h = create_mock_handle(128, 16, 2, 1, 1, 0);
    CHECK(h != NULL);

    // 1. Multi-chunk decode fails on chunk 2 -> chunk 1 must be rolled back with no KV hole
    int32_t toks[40];
    for (int i = 0; i < 40; ++i) toks[i] = 20 + (i % 10);
    mock_engine_fail_decode_after(1); // chunk 0 succeeds, chunk 1 fails
    CHECK(duplex_kv_decode_tokens(h, toks, 40, 0, 0, 0) < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_DECODE_FAILED);
    CHECK(duplex_kv_get_seq_pos_max(h, 0) == -1);
    CHECK(mock_engine_get_seq_cell_count(0) == 0);

    // 2. Decode fails AND rollback fails -> DUPLEX_KV_ERR_ROLLBACK_FAILED
    mock_engine_fail_decode_after(1);
    mock_engine_fail_seq_rm_next(1);
    CHECK(duplex_kv_decode_tokens(h, toks, 40, 0, 0, 0) < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_ROLLBACK_FAILED);
    duplex_kv_memory_clear(h);

    // 3. kv_unified text_sync overflow must NOT wipe existing text KV
    // Fill seq 1 with 100 tokens out of 128 shared pool
    int32_t fill[100];
    for (int i = 0; i < 100; ++i) fill[i] = 30;
    CHECK(duplex_kv_decode_tokens(h, fill, 100, 0, 1, 0) == 100);
    CHECK(duplex_kv_get_seq_remaining(h, 0, 0) == 28);

    int32_t bpos = duplex_kv_text_begin(h, 0, 0, "Hi:");
    CHECK(bpos == 3);
    int32_t reused = 0, decoded = 0;
    int32_t p1 = duplex_kv_text_sync(h, 0, "hello", 5, bpos, &reused, &decoded);
    CHECK(p1 == 8);

    // Attempt to sync 30 chars (3 + 30 = 33 > 28 remaining in unified pool)
    const char * too_long = "abcdefghijklmnopqrstuvwxyz0123";
    CHECK(duplex_kv_text_sync(h, 0, too_long, 30, p1, &reused, &decoded) == -5);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_KV_CAPACITY);
    // Existing KV for "Hi:hello" (pos 0..7) must remain completely intact!
    CHECK(duplex_kv_get_seq_pos_max(h, 0) == 7);
    CHECK(mock_engine_get_seq_cell_count(0) == 8);
    CHECK(mock_engine_seq_is_contiguous(0) == 1);

    // Follow-up valid edit still reuses "hel" prefix cleanly
    int32_t p2 = duplex_kv_text_sync(h, 0, "help!", 5, p1, &reused, &decoded);
    CHECK(p2 == 8 && reused == 3 && decoded == 2);
    CHECK(mock_engine_seq_is_contiguous(0) == 1);

    // 4. M-RoPE image accounting and eval failure rollback
    duplex_kv_memory_clear(h);
    uint8_t rgb[8 * 8 * 3] = {0};
    mock_engine_fail_eval_chunks_next(1);
    CHECK(duplex_kv_image_rgb(h, 0, 0, rgb, 8, 8) == -7);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_DECODE_FAILED);
    CHECK(mock_engine_get_seq_cell_count(0) == 0);

    int32_t ipos = duplex_kv_image_rgb(h, 0, 0, rgb, 8, 8);
    CHECK(ipos == 4); // 4 positions, 16 KV slots (12 extra)
    CHECK(duplex_kv_get_seq_remaining(h, 0, ipos) == 128 - 16);
    CHECK(duplex_kv_get_seq_remaining(h, 1, 0) == 128 - 16);

    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_context_count() == 0);
    CHECK(mock_engine_get_active_sampler_count() == 0);
    CHECK(mock_engine_get_active_audio_stream_count() == 0);
    printf("[PASS] test_fault_injection_and_kv_unified_safety\n");
}

static void assert_seq_tokens_match(duplex_kv_handle * h, int32_t seq_id, const char * expected_text) {
    int32_t expected[128];
    const int32_t n = duplex_kv_tokenize(
        h, expected_text, (int32_t) strlen(expected_text), expected, 128, 0, 0);
    CHECK(n >= 0);
    CHECK(duplex_kv_get_seq_next_pos(h, seq_id) == n);
    CHECK(mock_engine_get_seq_cell_count(seq_id) == n);
    for (int32_t i = 0; i < n; ++i) {
        CHECK(mock_engine_get_seq_cell_value(seq_id, i) == expected[i]);
    }
    // Cell immediately after the end must not exist
    CHECK(mock_engine_get_seq_cell_value(seq_id, n) == -1);
}

static void test_kv_rollback_semantics(void) {
    // 1. LCP partial rollback, shortening, manual mid-turn seq_rm sync, 2-seq isolation, and snapshot restore
    {
        mock_engine_reset();
        duplex_kv_handle * h = create_mock_handle(256, 64, 2, 0, 1, 0);
        CHECK(h != NULL);

        // Populate seq 1 as an independent bystander that must NEVER be disturbed by seq 0 rollbacks
        int32_t s1_pos = duplex_kv_text_begin(h, 1, 0, "S1:");
        CHECK(s1_pos == 3);
        int32_t r1 = 0, d1 = 0;
        s1_pos = duplex_kv_text_sync(h, 1, "keepme", 6, s1_pos, &r1, &d1);
        CHECK(s1_pos == 9);
        assert_seq_tokens_match(h, 1, "S1:keepme");

        // seq 0: "U:hello world"
        int32_t p0 = duplex_kv_text_begin(h, 0, 0, "U:");
        CHECK(p0 == 2);
        int32_t reused = 0, decoded = 0;
        p0 = duplex_kv_text_sync(h, 0, "hello world", -1, p0, &reused, &decoded);
        CHECK(p0 == 13 && reused == 0 && decoded == 11);
        assert_seq_tokens_match(h, 0, "U:hello world");

        // Identical text sync must be a true fast-path (0 seq_rm, 0 decode)
        mock_engine_reset_call_counters();
        p0 = duplex_kv_text_sync(h, 0, "hello world", -1, p0, &reused, &decoded);
        CHECK(p0 == 13 && reused == 11 && decoded == 0);
        CHECK(mock_engine_get_seq_rm_call_count() == 0);
        CHECK(mock_engine_get_decode_call_count() == 0);

        // ASR correction shortening + suffix rewrite: "hello world" -> "help!"
        // Prefix "U:hel" (pos 0..4) stays intact; pos 5..12 rolled back; "p!" decoded at pos 5..6
        mock_engine_reset_call_counters();
        p0 = duplex_kv_text_sync(h, 0, "help!", -1, p0, &reused, &decoded);
        CHECK(p0 == 7 && reused == 3 && decoded == 2);
        CHECK(mock_engine_get_seq_rm_call_count() == 1);
        CHECK(mock_engine_get_decode_call_count() == 1);
        assert_seq_tokens_match(h, 0, "U:help!");
        CHECK(mock_engine_get_seq_cell_value(0, 7) == -1);
        CHECK(mock_engine_get_seq_cell_value(0, 12) == -1);

        // Pure shortening: "help!" -> "he" (1 seq_rm, 0 decode)
        mock_engine_reset_call_counters();
        p0 = duplex_kv_text_sync(h, 0, "he", -1, p0, &reused, &decoded);
        CHECK(p0 == 4 && reused == 2 && decoded == 0);
        CHECK(mock_engine_get_seq_rm_call_count() == 1);
        CHECK(mock_engine_get_decode_call_count() == 0);
        assert_seq_tokens_match(h, 0, "U:he");

        // Manual mid-turn seq_rm removes part of the text body while keeping turn active
        p0 = duplex_kv_text_sync(h, 0, "abcdef", -1, p0, &reused, &decoded);
        CHECK(p0 == 8);
        CHECK(duplex_kv_seq_rm(h, 0, 5, -1) == 1); // drops "def", leaves "U:abc"
        CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_TEXT_ACTIVE);
        assert_seq_tokens_match(h, 0, "U:abc");
        p0 = duplex_kv_text_sync(h, 0, "abcXYZ", -1, 5, &reused, &decoded);
        CHECK(p0 == 8 && reused == 3 && decoded == 3);
        assert_seq_tokens_match(h, 0, "U:abcXYZ");

        // Snapshot save -> mutate -> snapshot load must restore exact cell values and reset state to IDLE
        uint8_t snap[4096];
        const size_t req = duplex_kv_state_seq_size(h, 0);
        CHECK(req > 0 && req <= sizeof(snap));
        CHECK(duplex_kv_state_seq_save(h, 0, snap, sizeof(snap)) == req);

        p0 = duplex_kv_text_sync(h, 0, "completely different", -1, p0, &reused, &decoded);
        CHECK(p0 == 22);
        assert_seq_tokens_match(h, 0, "U:completely different");

        CHECK(duplex_kv_state_seq_load(h, 0, snap, req) == req);
        CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_IDLE);
        assert_seq_tokens_match(h, 0, "U:abcXYZ");

        // Verify seq 1 was completely untouched throughout all seq 0 rollbacks/loads
        CHECK(duplex_kv_get_seq_state(h, 1) == DUPLEX_KV_SEQ_TEXT_ACTIVE);
        assert_seq_tokens_match(h, 1, "S1:keepme");

        // M-RoPE image rollback must fully reclaim extra KV slots
        CHECK(duplex_kv_seq_rm(h, 0, 0, -1) == 1);
        const int32_t rem_empty = duplex_kv_get_seq_remaining(h, 0, 0);
        uint8_t rgb[8 * 8 * 3] = {0};
        int32_t ipos = duplex_kv_image_rgb(h, 0, 0, rgb, 8, 8);
        CHECK(ipos == 4);
        CHECK(duplex_kv_get_seq_remaining(h, 0, ipos) == rem_empty - 16);
        CHECK(duplex_kv_seq_rm(h, 0, 0, -1) == 1);
        CHECK(duplex_kv_get_seq_remaining(h, 0, 0) == rem_empty);

        // AUDIO_STREAM: probe rollback keeps AUDIO_ACTIVE, prefix rollback drops to IDLE & frees stream
        int32_t apos = duplex_kv_audio_begin(h, 0, 0, 240, "AU:");
        CHECK(apos == 3);
        CHECK(mock_engine_get_active_audio_stream_count() == 1);
        float pcm[3840] = {0};
        int32_t rows = 0;
        apos = duplex_kv_audio_push_and_sync(h, 0, pcm, 3840, apos, &rows);
        CHECK(apos == 6 && rows == 3);
        int32_t probe_toks[2] = {20, 21};
        CHECK(duplex_kv_decode_tokens(h, probe_toks, 2, apos, 0, 1) == 8);
        CHECK(duplex_kv_seq_rm(h, 0, apos, -1) == 1);
        CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_AUDIO_ACTIVE);
        CHECK(mock_engine_get_active_audio_stream_count() == 1);
        // Rolling back before stream_start_pos (pos 0) must deactivate and free audio stream
        CHECK(duplex_kv_seq_rm(h, 0, 0, -1) == 1);
        CHECK(duplex_kv_get_seq_state(h, 0) == DUPLEX_KV_SEQ_IDLE);
        CHECK(mock_engine_get_active_audio_stream_count() == 0);

        duplex_kv_destroy(h);
        CHECK(mock_engine_get_active_context_count() == 0);
    }

    // 2. AUDIO_BATCH re-encode rollback & eval failure preserves prior prompt KV
    {
        mock_engine_reset();
        mock_engine_config cfg = mock_engine_default_config();
        cfg.support_audio = 1;
        cfg.support_audio_stream = 0; // force AUDIO_BATCH
        mock_engine_set_config(&cfg);

        duplex_kv_handle * h = create_mock_handle(256, 64, 2, 0, 1, 0);
        CHECK(h != NULL);
        CHECK(duplex_kv_get_input_mode(h) == DUPLEX_KV_INPUT_AUDIO_BATCH);

        // Write a prompt prefix at pos 0..3
        int32_t pfx[4] = {40, 41, 42, 43};
        CHECK(duplex_kv_decode_tokens(h, pfx, 4, 0, 0, 0) == 4);

        int32_t apos = duplex_kv_audio_begin(h, 0, 4, 240, "A:");
        CHECK(apos == 4);
        float pcm[4800] = {0};
        int32_t rows = 0;
        int32_t p1 = duplex_kv_audio_push_and_sync(h, 0, pcm, 4800, apos, &rows);
        CHECK(p1 > 4 && rows > 0);
        // Prompt prefix 0..3 must remain intact
        for (int32_t i = 0; i < 4; ++i) {
            CHECK(mock_engine_get_seq_cell_value(0, i) == pfx[i]);
        }

        // Next re-encode fails during eval_chunks -> audio region (>= 4) rolled back, prefix 0..3 intact!
        mock_engine_fail_eval_chunks_next(1);
        CHECK(duplex_kv_audio_push_and_sync(h, 0, pcm, 4800, p1, &rows) == -7);
        CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_DECODE_FAILED);
        CHECK(duplex_kv_get_seq_next_pos(h, 0) == 4);
        CHECK(mock_engine_get_seq_cell_value(0, 4) == -1);
        for (int32_t i = 0; i < 4; ++i) {
            CHECK(mock_engine_get_seq_cell_value(0, i) == pfx[i]);
        }

        duplex_kv_destroy(h);
        CHECK(mock_engine_get_active_context_count() == 0);
    }

    printf("[PASS] test_kv_rollback_semantics\n");
}

static void test_mrope_image_state_snapshot_roundtrip(void) {
    mock_engine_reset();
    duplex_kv_handle * h = create_mock_handle(64, 32, 2, 1, 1, 0);
    CHECK(h != NULL);

    // seq 0: 4 text tokens + 1 M-RoPE image (4 positions, 16 KV slots -> 12 extra slots)
    // Total occupied on seq 0 = 20 slots out of 64 unified pool -> 44 remaining
    int32_t pfx[4] = {20, 21, 22, 23};
    CHECK(duplex_kv_decode_tokens(h, pfx, 4, 0, 0, 0) == 4);
    uint8_t rgb[8 * 8 * 3] = {0};
    int32_t next_pos = duplex_kv_image_rgb(h, 0, 4, rgb, 8, 8);
    CHECK(next_pos == 8);
    CHECK(duplex_kv_get_seq_remaining(h, 0, next_pos) == 64 - 20);
    CHECK(duplex_kv_get_seq_remaining(h, 1, 0) == 64 - 20);

    // Save snapshot of seq 0 (must preserve M-RoPE extra_slot_spans)
    uint8_t snap[4096];
    const size_t req = duplex_kv_state_seq_size(h, 0);
    CHECK(req > 0 && req <= sizeof(snap));
    const size_t saved = duplex_kv_state_seq_save(h, 0, snap, sizeof(snap));
    CHECK(saved == req);

    // Wipe everything and verify pool is empty (64 remaining)
    duplex_kv_memory_clear(h);
    CHECK(duplex_kv_get_seq_remaining(h, 0, 0) == 64);

    // Restore seq 0 snapshot
    CHECK(duplex_kv_state_seq_load(h, 0, snap, saved) == saved);
    CHECK(duplex_kv_get_seq_next_pos(h, 0) == 8);
    // Remaining capacity MUST reflect the restored 12 M-RoPE extra slots (44, NOT 56!)
    CHECK(duplex_kv_get_seq_remaining(h, 0, 8) == 64 - 20);
    CHECK(duplex_kv_get_seq_remaining(h, 1, 0) == 64 - 20);

    // Trying to decode 45 tokens on seq 1 must be rejected as KV_CAPACITY (since only 44 remain)
    int32_t big[45];
    for (int i = 0; i < 45; ++i) big[i] = 30;
    CHECK(duplex_kv_decode_tokens(h, big, 45, 0, 1, 0) < 0);
    CHECK(duplex_kv_get_last_error(h) == DUPLEX_KV_ERR_KV_CAPACITY);
    // Exactly 44 tokens must fit cleanly
    CHECK(duplex_kv_decode_tokens(h, big, 44, 0, 1, 0) == 44);
    CHECK(duplex_kv_get_seq_remaining(h, 0, 8) == 0);
    CHECK(duplex_kv_get_seq_remaining(h, 1, 44) == 0);

    duplex_kv_destroy(h);
    CHECK(mock_engine_get_active_context_count() == 0);
    printf("[PASS] test_mrope_image_state_snapshot_roundtrip\n");
}

int main(void) {
    test_global_log_isolation();
    test_unified_error_and_state_model();
    test_per_sequence_sampler_independence();
    test_fault_injection_and_kv_unified_safety();
    test_kv_rollback_semantics();
    test_mrope_image_state_snapshot_roundtrip();
    printf("ALL API CONTRACT TESTS PASSED.\n");
    return 0;
}
