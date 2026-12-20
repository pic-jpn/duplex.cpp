// Regression test suite for KV context bounds, rollback consistency,
// NULL-logit guards, logit-biased sampling, kv_unified accounting,
// SWA rollback capability detection, and streaming audio marker deduplication.
//
// Build (MSVC):
//   cl /nologo /utf-8 /Iinclude tests\kv_context_safety.c build\duplex.lib /Febuild\kv_context_safety.exe
// Run:
//   build\kv_context_safety.exe <model.gguf> [mmproj.gguf] [backend_dir]

#include "duplex.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #expr); \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [mmproj.gguf] [backend_dir]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * mmproj_path = (argc >= 3 && argv[2][0] != '\0') ? argv[2] : NULL;
    const char * backend_dir = (argc >= 4 && argv[3][0] != '\0') ? argv[3] : NULL;
    char err[512] = {0};

    // 1. Small n_ctx (< 1024) batch clamping + partitioned KV + NULL-logit guard + text_sync overflow recovery
    {
        duplex_kv_create_params p = duplex_kv_create_params_default();
        p.model_path = model_path;
        p.backend_dir = backend_dir;
        p.n_ctx = 256;
        p.n_batch = 32;
        p.n_seq_max = 2;
        p.n_gpu_layers = 99;
        p.swa_full = 1;
        p.kv_unified = 0;

        duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
        if (!h) {
            fprintf(stderr, "create_ex failed: %s\n", err);
            return 1;
        }
        CHECK(duplex_kv_get_n_ctx(h) >= 256);
        CHECK(duplex_kv_get_n_batch(h) <= duplex_kv_get_n_ctx(h));
        CHECK(duplex_kv_get_n_seq_max(h) == 2);
        CHECK(duplex_kv_get_kv_unified(h) == 0);
        const int32_t ctx_seq = duplex_kv_get_n_ctx_seq(h);
        CHECK(ctx_seq > 0 && ctx_seq < duplex_kv_get_n_ctx(h));

        // Invalid seq_id guards
        int32_t tok = 1;
        CHECK(duplex_kv_decode_tokens(h, &tok, 1, 0, -1, 0) < 0);
        CHECK(duplex_kv_decode_tokens(h, &tok, 1, 0, 2, 0) < 0);
        CHECK(duplex_kv_text_begin(h, 2, 0, NULL) < 0);

        // Multi-chunk decode (n_tokens = 70 > n_batch = 32) with need_last_logit = 0
        int32_t bulk[70];
        for (int i = 0; i < 70; ++i) bulk[i] = 10 + (i % 8);
        CHECK(duplex_kv_decode_tokens(h, bulk, 70, 0, 0, 0) == 70);
        CHECK(duplex_kv_get_seq_pos_max(h, 0) == 69);
        CHECK(duplex_kv_get_seq_remaining(h, 0, 70) == ctx_seq - 70);

        // NULL-logit guard: sampling after need_last_logit=0 must return -2, NOT abort
        CHECK(duplex_kv_sample_next(h, 0.0f, 1, 1) == -2);
        int32_t b_id = 10;
        float b_val = -100.0f;
        CHECK(duplex_kv_sample_next_biased(h, 0.0f, 1, 1, &b_id, &b_val, 1) == -2);

        // Compute logits and verify sample_next_biased suppresses greedy winner
        CHECK(duplex_kv_decode_tokens(h, &tok, 1, 70, 0, 1) == 71);
        int32_t greedy_winner = duplex_kv_sample_next(h, 0.0f, 1, 1);
        CHECK(greedy_winner >= 0);
        float suppress = -10000.0f;
        int32_t biased_pick = duplex_kv_sample_next_biased(h, 0.0f, 1, 1, &greedy_winner, &suppress, 1);
        CHECK(biased_pick >= 0 && biased_pick != greedy_winner);

        // text_sync overflow (-5) must preserve st.tokens consistency with KV
        duplex_kv_memory_clear(h);
        CHECK(duplex_kv_get_seq_pos_max(h, 0) == -1);
        int32_t body_pos = duplex_kv_text_begin(h, 0, 0, "User: ");
        CHECK(body_pos > 0);
        int32_t reused = 0, decoded = 0;
        int32_t p1 = duplex_kv_text_sync(h, 0, "hello world from duplex", -1, body_pos, &reused, &decoded);
        CHECK(p1 > body_pos && reused == 0 && decoded > 0);

        // Build an oversized string that overflows ctx_seq
        char huge[2048];
        for (size_t i = 0; i < sizeof(huge) - 1; ++i) huge[i] = (i % 2 == 0) ? 'a' : ' ';
        huge[sizeof(huge) - 1] = '\0';
        CHECK(duplex_kv_text_sync(h, 0, huge, -1, p1, &reused, &decoded) == -5);

        // Follow-up sync with shared prefix must still reuse prior tokens accurately without KV hole
        int32_t p2 = duplex_kv_text_sync(h, 0, "hello world updated", -1, p1, &reused, &decoded);
        CHECK(p2 > body_pos && reused >= 2 && decoded > 0);
        CHECK(duplex_kv_get_seq_pos_max(h, 0) == p2 - 1);

        // memory_clear must deactivate open text turn
        duplex_kv_memory_clear(h);
        CHECK(duplex_kv_text_sync(h, 0, "after clear", -1, 0, &reused, &decoded) == -2);

        duplex_kv_destroy(h);
        printf("[PASS] Core KV bounds, NULL-logit guard, logit bias, and text_sync recovery\n");
    }

    // 2. kv_unified = 1 shared pool accounting across seq 0 and seq 1
    {
        duplex_kv_create_params p = duplex_kv_create_params_default();
        p.model_path = model_path;
        p.backend_dir = backend_dir;
        p.n_ctx = 256;
        p.n_seq_max = 2;
        p.n_gpu_layers = 99;
        p.swa_full = 1;
        p.kv_unified = 1;

        duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
        CHECK(h != NULL);
        CHECK(duplex_kv_get_kv_unified(h) == 1);
        const int32_t total_ctx = duplex_kv_get_n_ctx(h);
        CHECK(duplex_kv_get_n_ctx_seq(h) == total_ctx);

        int32_t toks[40];
        for (int i = 0; i < 40; ++i) toks[i] = 12;
        CHECK(duplex_kv_decode_tokens(h, toks, 40, 0, 1, 0) == 40);
        // Remaining on seq 0 at pos 0 must reflect the 40 slots already used by seq 1
        CHECK(duplex_kv_get_seq_remaining(h, 0, 0) == total_ctx - 40);
        duplex_kv_destroy(h);
        printf("[PASS] kv_unified cross-sequence KV budget accounting\n");
    }

    // 3. Optional multimodal checks (SWA capability guard, <aud_beg> dedup, audio_flush, vision)
    if (mmproj_path) {
        // On SWA models (e.g. Gemma 4), swa_full = 0 must NOT advertise unbounded partial rollback
        {
            duplex_kv_create_params p_swa = duplex_kv_create_params_default();
            p_swa.model_path = model_path;
            p_swa.backend_dir = backend_dir;
            p_swa.n_ctx = 512;
            p_swa.n_seq_max = 1;
            p_swa.n_gpu_layers = 99;
            p_swa.swa_full = 0;
            duplex_kv_handle * h_swa = duplex_kv_create_ex(&p_swa, err, sizeof(err));
            CHECK(h_swa != NULL);
            printf("[INFO] swa_full=0 supports_partial_rollback=%d\n",
                   duplex_kv_supports_partial_rollback(h_swa));
            duplex_kv_destroy(h_swa);
        }

        duplex_kv_create_params p = duplex_kv_create_params_default();
        p.model_path = model_path;
        p.mmproj_path = mmproj_path;
        p.backend_dir = backend_dir;
        p.n_ctx = 2048;
        p.n_seq_max = 2;
        p.n_gpu_layers = 99;
        p.swa_full = 1;

        duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
        if (!h) {
            fprintf(stderr, "multimodal create_ex failed: %s\n", err);
            return 1;
        }
        CHECK(duplex_kv_get_n_ubatch(h) >= 1024);

        if (duplex_kv_supports_audio_stream(h)) {
            // Mutual exclusion between text_begin and audio_begin
            CHECK(duplex_kv_text_begin(h, 0, 0, "User:") >= 0);
            CHECK(duplex_kv_audio_begin(h, 0, 5, 240, "") < 0);
            duplex_kv_text_end(h, 0);
            duplex_kv_memory_clear(h);

            // Verify <aud_beg> deduplication when caller includes <|audio> in audio_open_prefix
            int32_t pos_without_tag = duplex_kv_audio_begin(h, 0, 0, 240, "<|turn>user\n");
            CHECK(pos_without_tag > 0);
            duplex_kv_audio_end(h, 0);
            duplex_kv_memory_clear(h);

            int32_t pos_with_tag = duplex_kv_audio_begin(h, 0, 0, 240, "<|turn>user\n<|audio>");
            CHECK(pos_with_tag == pos_without_tag);

            // Push 300ms of silence + flush tail
            const int32_t sr = duplex_kv_get_sample_rate(h);
            const int32_t n_pcm = (sr * 300) / 1000;
            float * pcm = (float *) calloc((size_t) n_pcm, sizeof(float));
            int32_t rows_step = 0, rows_flush = 0;
            int32_t pos_after_push = duplex_kv_audio_push_and_sync(h, 0, pcm, n_pcm, pos_with_tag, &rows_step);
            CHECK(pos_after_push >= pos_with_tag);
            int32_t pos_after_flush = duplex_kv_audio_flush(h, 0, 0, pos_after_push, &rows_flush);
            CHECK(pos_after_flush >= pos_after_push);
            CHECK(rows_step + rows_flush > 0);
            free(pcm);
            duplex_kv_audio_end(h, 0);
            duplex_kv_memory_clear(h);
            printf("[PASS] Streaming audio marker dedup + audio_flush (rows=%d+%d)\n", rows_step, rows_flush);
        }

        if (duplex_kv_supports_vision(h)) {
            uint8_t rgb[64 * 64 * 3] = {0};
            int32_t rem_before = duplex_kv_get_seq_remaining(h, 0, 0);
            int32_t next_pos = duplex_kv_image_rgb(h, 0, 0, rgb, 64, 64);
            CHECK(next_pos > 0);
            int32_t rem_after = duplex_kv_get_seq_remaining(h, 0, next_pos);
            CHECK(rem_after <= rem_before - next_pos);
            printf("[PASS] Vision RGB encode + remaining KV budget (%d -> %d, pos=%d)\n",
                   rem_before, rem_after, next_pos);
        }

        duplex_kv_destroy(h);
    }

    printf("ALL TESTS PASSED.\n");
    return 0;
}
