// Smoke test with ggml-org/SmolVLM-256M-Instruct-GGUF and its matching mmproj.
// cc -Iinclude tests/image_rgb.c -Lbuild -lduplex -Wl,-rpath,"$PWD/build" -o build/image_rgb
// build/image_rgb model.gguf mmproj.gguf
#include "duplex.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "Failed: %s\n", #expr); exit(1); } } while (0)

static int32_t decode(duplex_kv_handle * h, int32_t seq, int32_t pos, const char * text) {
    int32_t ids[128];
    int32_t n = duplex_kv_tokenize(h, text, (int32_t) strlen(text), ids, 128, 0, 1);
    CHECK(n > 0);
    CHECK(duplex_kv_decode_tokens(h, ids, n, pos, seq, 1) == pos + n);
    return pos + n;
}

int main(int argc, char ** argv) {
    CHECK(argc == 3);
    char err[512] = {0};
    uint8_t rgb[64 * 64 * 3] = {0};
    duplex_kv_handle * h = duplex_kv_create(argv[1], NULL, NULL, 4096, 2, 0, 1, 0, err, sizeof(err));
    if (!h) { fprintf(stderr, "%s\n", err); return 1; }
    CHECK(!duplex_kv_supports_vision(h));
    CHECK(duplex_kv_image_rgb(h, 0, 0, rgb, 64, 64) < 0);
    duplex_kv_destroy(h);

    h = duplex_kv_create(argv[1], argv[2], NULL, 4096, 2, 0, 1, 0, err, sizeof(err));
    if (!h) { fprintf(stderr, "%s\n", err); return 1; }
    CHECK(duplex_kv_supports_vision(h));
    CHECK(duplex_kv_get_input_mode(h) == DUPLEX_KV_INPUT_TEXT_ONLY);
    CHECK(duplex_kv_image_rgb(h, 0, 0, NULL, 64, 64) < 0);
    CHECK(duplex_kv_image_rgb(h, 0, 0, rgb, 0, 64) < 0);
    CHECK(duplex_kv_image_rgb(h, 0, 0, rgb, 64, 4097) < 0);
    CHECK(duplex_kv_image_rgb(h, 2, 0, rgb, 64, 64) < 0);
    CHECK(duplex_kv_image_rgb(h, 0, 2047, rgb, 64, 64) < 0);
    CHECK(duplex_kv_text_begin(h, 0, 0, NULL) == 0);
    CHECK(duplex_kv_image_rgb(h, 0, 0, rgb, 64, 64) < 0);
    duplex_kv_text_end(h, 0);

    for (int seq = 0; seq < 2; ++seq) {
        memset(rgb, 0, sizeof(rgb));
        for (size_t i = 2 * seq; i < sizeof(rgb); i += 3) rgb[i] = 255;
        int32_t pos = decode(h, seq, 0, "<|im_start|>User:");
        int32_t next = duplex_kv_image_rgb(h, seq, pos, rgb, 64, 64);
        CHECK(next > pos);
        pos = decode(h, seq, next, "What color is this image? Answer in one word.<end_of_utterance>\nAssistant:");
        const char * expected = seq ? "blue" : "red";
        char answer[256] = {0};
        size_t used = 0;
        for (int i = 0; i < 16; ++i) {
            int32_t id = duplex_kv_sample_next(h, 0, 1, 1);
            CHECK(id >= 0);
            if (duplex_kv_is_eog(h, id)) break;
            int32_t n = duplex_kv_token_to_piece(h, id, answer + used, (int32_t) (sizeof(answer) - used - 1));
            CHECK(n >= 0 && (size_t) n < sizeof(answer) - used);
            used += n;
            CHECK(duplex_kv_decode_tokens(h, &id, 1, pos, seq, 1) == pos + 1);
            ++pos;
        }
        printf("%s image -> %s\n", expected, answer);
        for (size_t i = 0; i < used; ++i) answer[i] = (char) tolower((unsigned char) answer[i]);
        CHECK(strstr(answer, expected) != NULL);
    }
    duplex_kv_destroy(h);
    return 0;
}
