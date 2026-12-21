# duplex.cpp

[日本語](README.md)

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg) ![CMake](https://img.shields.io/badge/CMake-3.18%2B-064F8C.svg) ![C ABI](https://img.shields.io/badge/ABI-Stable%20C%20API%20v1-brightgreen.svg) ![Powered by llama.cpp](https://img.shields.io/badge/Powered%20by-llama.cpp%20%2B%20mtmd-orange.svg)

**`duplex.cpp`** is a thin, **low-level C/C++ ABI shim** built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) + `mtmd` for in-process KV-cache control in **full-duplex voice dialogue** systems.

It exposes a stable, opaque-handle C ABI (`duplex.dll` / `libduplex.so` / `libduplex.dylib`) insulated from `llama.cpp` internal struct churn, providing the core primitives needed to stream 240ms–400ms audio chunks (or incremental Streaming ASR text diffs) into the KV cache, run 1-step **Logit Probes** for turn-taking/interruption decisions, and immediately rewind temporary probes or corrections via **partial KV rollback**.

### Scope (What It Does / Does Not Do)

| Provided by `duplex.cpp` (Low-Level KV Primitives) | Responsibility of the Host Application |
|---|---|
| Incremental audio, LCP-diff text, and RGB image KV ingestion | Microphone capture, speaker playback, and audio resampling |
| 1-step Logit Probe and targeted token logit extraction | VAD and final turn-start / turn-end / barge-in policy |
| Partial KV rollback, failure recovery, and KV slot budgeting | TTS playback and audio cancellation on interruption |
| Multi-sequence KV isolation, per-sequence samplers, and turn state tracking | Synchronization between played TTS audio and conversation history |
| Stable C ABI shielding FFI callers from `llama.cpp` struct changes | Application-level dialogue state machine and prompt templates |

---

## How It Works (30-Second Summary)

A full-duplex turn runs four operations continuously on the same KV cache:

1. **Incremental Ingest**: Append 240ms audio embeddings (or Longest-Common-Prefix diffs of Streaming ASR partial transcripts) to the tail of the KV cache.
2. **1-Step Logit Probe**: Decode a short probe prompt and read logits for only the decision tokens (e.g., `[WAIT, BACKCHANNEL, SPEAK, INTERRUPT]`).
3. **Instant Partial Rollback**: Rewind temporary probe tokens or superseded ASR suffixes immediately via `duplex_kv_seq_rm`.
4. **Zero Re-Prefill Generation**: Once the user finishes speaking, start generating response tokens directly from the already-populated KV cache (measured ~50ms/step probe and ~40ms TTFT on Gemma 4 E4B / ROCm).

```mermaid
flowchart LR
    A["1. Incremental Audio / ASR Ingest"] --> B["2. 1-Step Logit Probe"]
    B --> C["3. Instant seq_rm Rollback"]
    C -->|"Wait / Continue"| A
    C -->|"Speak"| D["4. Generate Directly from KV"]
```

### Three Input Modes (Auto-Detected)

`duplex_kv_create_ex()` never hardcodes model names; it inspects `mmproj_path` and runtime `mtmd` capabilities to select the mode automatically:

| Mode (`duplex_kv_input_mode`) | Detection Condition | Example Models | KV Sync Method & Complexity | Role in Realtime Dialogue |
|---|---|---|---|---|
| **`DUPLEX_KV_INPUT_AUDIO_STREAM` (2)** | `mmproj` + audio + streaming encoder | Gemma 4 E4B (Causal Streaming Encoder) | `duplex_kv_audio_*` (append new frames only / $O(1)$) | **Recommended (native audio)** |
| **`DUPLEX_KV_INPUT_TEXT_ONLY` (0)** | No `mmproj`, or non-audio `mmproj` | Any text GGUF LLM (Gemma 4 12B / Qwen3 / Llama, etc.) | `duplex_kv_text_*` (LCP prefix-diff rollback + append) | **Recommended (text LLM + external ASR)** |
| **`DUPLEX_KV_INPUT_AUDIO_BATCH` (1)** | `mmproj` + audio + non-streaming encoder | Qwen-Omni / Ultravox (Non-Causal Encoder) | `duplex_kv_audio_*` (re-encode accumulated PCM from turn start / $O(T^2)$) | **Compatibility fallback** (short utterances / larger `step_ms`) |

---

## Comparison with Existing Approaches (Pros / Cons)

In the landscape of spoken dialogue architectures, `duplex.cpp` bridges **general-purpose LLM capabilities** and **full-duplex-style low-latency turn-taking / barge-in**:

| Aspect | ASR → LLM → TTS Cascade (Turn-based / HTTP) | End-to-End Full-Duplex Speech Models (e.g., Moshi) | **`duplex.cpp` (In-Process `llama.cpp` KV Control)** |
|---|---|---|---|
| **Model Flexibility & Ecosystem** | **High** (swap in any text LLM) | Low (locked to dedicated speech architecture & weights) | **High** (works with any GGUF LLM and audio/vision `mmproj`) |
| **Response Latency (TTFT) & Lookahead** | High (waits for VAD end + re-prefills prompt each turn) | **Ultra-low** (continuous simultaneous audio streams) | **Low** (incremental KV ingest during speech; no re-prefill on commit) |
| **Backchannel & Interruption Control** | Hard (no mid-utterance KV probing) | Learned implicitly (harder to steer via prompts) | **High** (1-step Logit Probe + instant `seq_rm` rollback) |
| **Native Overlapping Voice & Prosody** | External TTS required | **Native end-to-end** | External TTS required (text generation + TTS sync) |
| **Tool Use, Knowledge & Multilingual Quality** | **Strong** (full general LLM capability) | Often narrower than frontier text LLMs | **Strong** (full general LLM capability) |

> **Why an in-process C ABI shim instead of `llama-server` (HTTP) or direct `libllama` FFI?**
> Per-240ms KV appends, 1-step probes, and immediate `seq_rm` rollbacks are awkward across HTTP boundaries, while binding `llama.cpp` C structs directly in Python/FFI breaks whenever upstream struct layouts change. `duplex.cpp` sits cleanly in between with an opaque-handle, primitive-only C ABI.

### Honest Trade-offs (Cons / When Not to Use)

- **Not native end-to-end audio synthesis**: Unlike Moshi, `duplex.cpp` does not synthesize overlapping speech waveforms directly; TTS playback, barge-in audio cancellation, and playback-position tracking live in the host app.
- **Higher-level full-duplex orchestration is left to your app**: VAD, TTS synchronization, barge-in cancellation, and transcript alignment must be implemented in the host application.
- **Coupled to `llama.cpp` headers at build time**: While the external C ABI stays stable, `duplex.cpp` links directly against `llama.h` / `mtmd.h`. Rebuild `duplex.cpp` whenever you upgrade `llama.cpp`.
- **`AUDIO_BATCH` quadratic cost**: Non-causal audio encoders re-encode accumulated PCM from turn start ($O(T^2)$ cumulative work). Prefer `AUDIO_STREAM` or `TEXT_ONLY` for long realtime sessions.
- **Overkill for standard turn-based chat**: For standard HTTP chat serving or multi-tenant workloads, `llama-server` is simpler and better suited.

---

## Quick Start

> **Reference Application**: For a complete host application implementing microphone capture, Streaming ASR, Logit Probe turn-taking, TTS playback, and barge-in handling on top of `duplex.cpp`, see [**DuplexKit**](https://github.com/pic-jpn/DuplexKit).

### Minimal Python (`ctypes`) Example

```python
import ctypes
import os

llama_dir = r"C:\path\to\llama-rocm"
shim_path = r"D:\path\to\duplex.cpp\build\duplex.dll"
if os.name == "nt":
    os.add_dll_directory(llama_dir)
    os.add_dll_directory(os.path.dirname(shim_path))

lib = ctypes.CDLL(shim_path)

# 1. Verify ABI version (optionally silence process-wide llama/mtmd logs explicitly)
lib.duplex_kv_api_version.restype = ctypes.c_int32
assert lib.duplex_kv_api_version() == 1

lib.duplex_kv_set_global_log_enabled.argtypes = [ctypes.c_int32]
lib.duplex_kv_set_global_log_enabled(0)

# 2. Create handle
lib.duplex_kv_create.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.c_char_p, ctypes.c_int32,
]
lib.duplex_kv_create.restype = ctypes.c_void_p

err = ctypes.create_string_buffer(512)
h = lib.duplex_kv_create(
    b"path/to/gemma4-e4b.gguf",
    b"path/to/mmproj-gemma4-e4b.gguf",
    llama_dir.encode("utf-8"),
    6144,  # n_ctx
    2,     # n_seq_max (seq_id=0: dialogue, seq_id=1: interruption monitor)
    99,    # n_gpu_layers
    1,     # swa_full (required for arbitrary rollback on SWA models)
    0,     # verbose (kept for ABI compat; use duplex_kv_set_global_log_enabled)
    err,
    len(err),
)
if not h:
    raise RuntimeError(err.value.decode("utf-8", "replace"))

# 3. Begin audio turn -> push 240ms chunk -> flush tail -> end turn
lib.duplex_kv_audio_begin.argtypes = [
    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p
]
lib.duplex_kv_audio_begin.restype = ctypes.c_int32

lib.duplex_kv_audio_push_and_sync.argtypes = [
    ctypes.c_void_p, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
]
lib.duplex_kv_audio_push_and_sync.restype = ctypes.c_int32

lib.duplex_kv_audio_flush.argtypes = [
    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
]
lib.duplex_kv_audio_flush.restype = ctypes.c_int32

pos = lib.duplex_kv_audio_begin(h, 0, 0, 240, b"")
n_rows = ctypes.c_int32(0)
pcm_chunk = (ctypes.c_float * 3840)()  # 16kHz * 0.24s
pos = lib.duplex_kv_audio_push_and_sync(h, 0, pcm_chunk, 3840, pos, ctypes.byref(n_rows))
pos = lib.duplex_kv_audio_flush(h, 0, 0, pos, ctypes.byref(n_rows))

# 4. Cleanup
lib.duplex_kv_audio_end(h, 0)
lib.duplex_kv_destroy(h)
```

### Minimal C / C++ Example

```c
#include "duplex.h"
#include <stdio.h>

int main(void) {
    duplex_kv_set_global_log_enabled(0);

    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = "gemma4-e4b.gguf";
    p.mmproj_path = "mmproj-gemma4-e4b.gguf";
    p.backend_dir = "./llama-bin";

    char err[512] = {0};
    duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
    if (!h) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }

    printf("mode=%d sr=%d n_ctx_seq=%d partial_rollback=%d\n",
        duplex_kv_get_input_mode(h),
        duplex_kv_get_sample_rate(h),
        duplex_kv_get_n_ctx_seq(h),
        duplex_kv_supports_partial_rollback(h));

    duplex_kv_destroy(h);
    return 0;
}
```

---

## Detailed Specification

### 1. 240ms Chunk Processing Sequence

```mermaid
sequenceDiagram
    participant Mic as Microphone (240ms PCM)
    participant App as Host App (+ External ASR)
    participant Shim as duplex.cpp
    participant KV as llama.cpp KV Cache

    alt Audio Mode (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_begin(seq_id=0, start_pos, step_ms=240)
    else Text Mode (TEXT_ONLY)
        App->>Shim: duplex_kv_text_begin(seq_id=0, start_pos, text_open_prefix)
    end

    loop Every 240ms chunk (while speaking)
        Mic->>App: PCM float32 chunk
        alt AUDIO_STREAM (2)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: Append only new audio embedding rows
        else AUDIO_BATCH (1)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: seq_rm to start_pos -> re-encode accumulated PCM
        else TEXT_ONLY (0)
            Note over App: External Streaming ASR updates partial text
            App->>Shim: duplex_kv_text_sync(partial_asr_text)
            Shim->>KV: seq_rm diverged LCP suffix -> decode new suffix
        end
        Shim-->>App: Updated kv_pos

        Note over App,KV: Turn-taking Logit Probe (common across all 3 modes)
        App->>Shim: duplex_kv_decode_tokens(probe_tokens, start_pos=kv_pos, need_last_logit=1)
        Shim->>KV: Evaluate temporary probe tokens
        App->>Shim: duplex_kv_get_logits_subset([WAIT, BC, SPEAK, INT])
        Shim-->>App: Logits for requested token IDs only
        App->>Shim: duplex_kv_seq_rm(seq_id=0, p0=kv_pos, p1=-1)
        Shim->>KV: Immediately rollback temporary probe tokens
    end

    Note over App,KV: Turn commit -> flush tail -> generate response
    alt Audio Mode (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_flush(seq_id=0, end_stream=0)
        App->>Shim: duplex_kv_audio_end(seq_id=0)
    else Text Mode (TEXT_ONLY)
        App->>Shim: duplex_kv_text_end(seq_id=0)
    end
    App->>Shim: duplex_kv_decode_tokens(turn_close_tokens, need_last_logit=1)
    loop Token generation (until EOG)
        App->>Shim: duplex_kv_sample_next_seq(seq_id=0, temp, top_k, seed)
        Shim-->>App: next_token_id
        App->>Shim: duplex_kv_decode_tokens([next_token_id], need_last_logit=1)
    end
```

### 2. Multi-Sequence KV & Sampler Isolation

With `n_seq_max >= 2`, a single model context maintains independent KV spaces and independent per-sequence sampler states (`duplex_kv_sample_next_seq`). Interruption monitoring on `seq_id = 1` never disturbs the main dialogue KV or sampler RNG state on `seq_id = 0`.

```mermaid
flowchart LR
    subgraph Seq0["seq_id = 0 : Main Dialogue KV & Sampler 0"]
        direction LR
        P0["System Prompt"] --> U0["User Audio / ASR Text"] --> R0["AI Response Tokens"]
    end

    subgraph Seq1["seq_id = 1 : Interruption Monitor KV & Sampler 1"]
        direction LR
        P1["Interruption Prompt"] --> U1["Barge-in Audio / ASR Text"] --> J1["CONTINUE / HOLD / YIELD / STEER"]
    end
```

### 3. Per-Sequence Turn State Model

Each `seq_id` follows an explicit state machine observable via `duplex_kv_get_seq_state(h, seq_id)`:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> AUDIO_ACTIVE: audio_begin()
    IDLE --> TEXT_ACTIVE: text_begin()
    AUDIO_ACTIVE --> IDLE: audio_end() / memory_clear() / state_seq_load() / prefix seq_rm()
    TEXT_ACTIVE --> IDLE: text_end() / memory_clear() / state_seq_load() / prefix seq_rm()
```

- **`DUPLEX_KV_SEQ_IDLE (0)`**: Allows `decode_tokens`, `image_rgb`, `audio_begin`, `text_begin`, `seq_rm`, and `state_seq_save/load`.
- **`DUPLEX_KV_SEQ_AUDIO_ACTIVE (1)`**: Allows `audio_push_and_sync`, `audio_flush`, `audio_end`, `decode_tokens` (probe), and `seq_rm`. Rejects `text_begin` and `image_rgb` with `DUPLEX_KV_ERR_INVALID_STATE`. After `audio_flush(..., end_stream=1, ...)`, further `push`/`flush` calls are rejected with `DUPLEX_KV_ERR_INVALID_STATE` until `audio_end` or `audio_begin`.
- **`DUPLEX_KV_SEQ_TEXT_ACTIVE (2)`**: Allows `text_sync`, `text_end`, `decode_tokens` (probe), and `seq_rm`. Rejects `audio_begin` and `image_rgb` with `DUPLEX_KV_ERR_INVALID_STATE`.
- Use `duplex_kv_get_seq_next_pos(h, seq_id)` (`0` if empty, else `pos_max + 1`) to query the next valid write position safely.

### 4. Unified Error Model, Capacity Accounting, and Rollback Safety

- **Unified Error Inspection**: Existing ABI v1 return values are preserved for backwards compatibility, while every API call (including `void` and `size_t` functions) updates per-handle error state readable via `duplex_kv_get_last_error(h)` (`duplex_kv_error`) and `duplex_kv_get_last_error_message(h)`.
- **Accurate KV Slot Budgeting (M-RoPE & `kv_unified`)**: `duplex_kv_get_seq_remaining(h, seq_id, current_pos)` accounts for both temporal positions, M-RoPE extra image slots (`n_tokens > n_pos`), and cross-sequence occupancy when `kv_unified = 1`.
- **Non-Destructive Pre-Checks & Automatic Partial Rollback**:
  - `duplex_kv_text_sync` and `AUDIO_BATCH` re-encode validate post-rollback KV capacity before removing existing KV entries, preserving prior context on overflow (`DUPLEX_KV_ERR_KV_CAPACITY`).
  - Decodes exceeding `n_batch` are chunked automatically; if a later chunk fails, partial writes are rolled back automatically (or `DUPLEX_KV_ERR_ROLLBACK_FAILED` is reported if rollback itself fails).

### 5. Still Images (`duplex_kv_image_rgb`)

Vision support is independent of the three input modes (a vision-only `mmproj` reports `TEXT_ONLY` with `duplex_kv_supports_vision(h) == 1`).

1. Convert the image to packed RGB24 (top row first, no row padding, 1–4096 px per side).
2. Ensure `seq_id` is in `DUPLEX_KV_SEQ_IDLE` (no active audio/text turn).
3. Call `duplex_kv_image_rgb(h, seq_id, pos, rgb, width, height)` at the image slot in your chat template and continue decoding from the returned position. See [tests/image_rgb.c](tests/image_rgb.c) for a working example.

---

## C API Overview

See [include/duplex.h](include/duplex.h) for full signatures and documentation.

| Category | Functions |
|---|---|
| **Version / Log / Error** | `duplex_kv_api_version`, `duplex_kv_set_global_log_enabled`, `duplex_kv_get_last_error`, `duplex_kv_get_last_error_message`, `duplex_kv_clear_last_error` |
| **Lifecycle** | `duplex_kv_create_params_default`, `duplex_kv_create_ex`, `duplex_kv_create`, `duplex_kv_destroy` |
| **Model & Context Info** | `duplex_kv_get_input_mode`, `duplex_kv_get_sample_rate`, `duplex_kv_supports_audio_stream`, `duplex_kv_supports_vision`, `duplex_kv_supports_seq_remove`, `duplex_kv_supports_partial_rollback`, `duplex_kv_supports_state_snapshot`, `duplex_kv_get_n_vocab`, `duplex_kv_get_n_embd`, `duplex_kv_get_n_ctx`, `duplex_kv_get_n_ctx_seq`, `duplex_kv_get_n_batch`, `duplex_kv_get_n_ubatch`, `duplex_kv_get_n_seq_max`, `duplex_kv_get_kv_unified`, `duplex_kv_get_meta_str`, `duplex_kv_get_default_media_marker` |
| **Tokenization** | `duplex_kv_tokenize`, `duplex_kv_token_to_piece`, `duplex_kv_is_eog` |
| **KV / State / Budget / Snapshot** | `duplex_kv_memory_clear`, `duplex_kv_seq_rm`, `duplex_kv_get_seq_pos_min`, `duplex_kv_get_seq_pos_max`, `duplex_kv_get_seq_next_pos`, `duplex_kv_get_seq_state`, `duplex_kv_get_seq_remaining`, `duplex_kv_state_seq_size`, `duplex_kv_state_seq_save`, `duplex_kv_state_seq_load` |
| **Decode / Logits / Sampling** | `duplex_kv_decode_tokens`, `duplex_kv_get_logits_subset`, `duplex_kv_sample_next`, `duplex_kv_sample_next_seq`, `duplex_kv_sample_next_biased`, `duplex_kv_sample_next_biased_seq`, `duplex_kv_sampler_reset` |
| **Audio Turn** | `duplex_kv_audio_begin`, `duplex_kv_audio_push_and_sync`, `duplex_kv_audio_flush`, `duplex_kv_audio_end` |
| **Vision** | `duplex_kv_supports_vision`, `duplex_kv_image_rgb` |
| **Text Turn (LCP Diff)** | `duplex_kv_text_begin`, `duplex_kv_text_sync`, `duplex_kv_text_end` |

---

## Building & Testing

### Prerequisites
- C++17 compiler (Windows: Visual Studio 2022+ / MSVC, Linux: GCC / Clang, macOS: Apple Clang)
- CMake 3.18+ (Ninja recommended)
- Headers (`include/`, `ggml/include/`, `tools/mtmd/`) and shared libraries from the **exact same `llama.cpp` commit** used at runtime

### Windows (with prebuilt `llama.cpp` release DLLs)

1. **Fetch matching `llama.cpp` headers**
   ```powershell
   git init third_party/llama.cpp
   git -C third_party/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
   git -C third_party/llama.cpp config core.sparseCheckout true
   Set-Content third_party/llama.cpp/.git/info/sparse-checkout -Value @("include/", "ggml/include/", "tools/mtmd/")
   git -C third_party/llama.cpp fetch --depth 1 --filter=blob:none origin <FULL_COMMIT_SHA>
   git -C third_party/llama.cpp checkout FETCH_HEAD
   ```

2. **Generate MSVC import libraries (`.lib`) from DLLs**
   ```powershell
   .\scripts\gen_import_libs.ps1 `
     -DllDir "C:\path\to\llama-prebuilt" `
     -OutDir ".\build\import_libs"
   ```

3. **Build & Run CTest (in Developer Command Prompt / `vcvars64.bat`)**
   ```powershell
   cmake -S . -B build -G Ninja `
     -DCMAKE_BUILD_TYPE=Release `
     -DLLAMA_CPP_DIR=".\third_party\llama.cpp" `
     -DLLAMA_BUILD_DIR=".\build\import_libs" `
     -DDUPLEX_BUILD_TESTS=ON

   cmake --build build
   ctest --test-dir build --output-on-failure
   ```

### Linux / macOS (with `llama.cpp` built from source)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="/path/to/llama.cpp" \
  -DLLAMA_BUILD_DIR="/path/to/llama.cpp/build" \
  -DDUPLEX_BUILD_TESTS=ON

cmake --build build
ctest --test-dir build --output-on-failure
```

### Test Suites & Sanitizers (ASan / UBSan)

- **Model-free CTest suite (< 1s, CI-friendly)**:
  - [tests/api_contract.c](tests/api_contract.c): Verifies global log isolation, unified errors, sequence state transitions, per-sequence sampler independence, fault-injected partial rollback recovery, and cell-level KV rollback semantics.
  - [tests/kv_state_fuzz.c](tests/kv_state_fuzz.c): Runs 1,000 consecutive Probe rollbacks, post-Probe ASR correction, and property-based randomized operation sequences across all 3 input modes × `kv_unified` (0/1).
- **Sanitizers**: Pass `-DDUPLEX_ENABLE_SANITIZERS=ON` to enable `/fsanitize=address` (MSVC) or `-fsanitize=address,undefined` (GCC/Clang).
- **Live GGUF regression tests**: Pass `-DDUPLEX_TEST_MODEL=<model.gguf>` (and optionally `-DDUPLEX_TEST_MMPROJ`, `-DDUPLEX_TEST_BACKEND_DIR`) to register [tests/kv_context_safety.c](tests/kv_context_safety.c) with CTest.

---

## Operational Notes

1. **Match `llama.cpp` headers and runtime binaries**: Rebuild `duplex.cpp` whenever updating `llama.cpp`.
2. **Process-wide globals (logging & backend lifecycle)**:
   - `duplex_kv_create_ex()` never mutates global log callbacks. Call `duplex_kv_set_global_log_enabled(0)` explicitly during process startup if you want to silence logs.
   - `llama_backend_init()` / `ggml_backend_load_all*()` are initialized once for the lifetime of the process and intentionally not torn down on `duplex_kv_destroy()` to keep multi-handle / co-resident usage safe.
3. **Thread safety**: A single `duplex_kv_handle *` is not thread-safe; serialize calls externally.
4. **Windows OpenMP runtime conflict (`OMP: Error #15`)**: Avoid loading both Intel `libiomp5md.dll` (NumPy/PyTorch) and LLVM `libomp.dll` (`llama.cpp`) in the same process—run inference in a dedicated worker process or set `KMP_DUPLICATE_LIB_OK=TRUE`.
5. **SWA models & `swa_full`**: Set `swa_full = 1` for arbitrary partial KV rollback on Sliding Window Attention models such as Gemma 4.
6. **Audio-begin deduplication & tail flush**: In `AUDIO_STREAM` mode, trailing audio-begin markers in `audio_open_prefix` are automatically deduplicated; call `duplex_kv_audio_flush` before `duplex_kv_audio_end` to commit buffered tail frames.
7. **`duplex_kv_token_to_piece` buffer**: Output is **not NUL-terminated**; slice using the returned byte count.
8. **No bundled models or binaries**: GGUF models, `mmproj`, and `llama.cpp` shared libraries are not included in this repository.

---

## References & Related Projects

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — Core GGUF inference engine and `mtmd` multimodal encoder framework.
- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** / **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — Fast native ASR/TTS projects in the ggml ecosystem.
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — Pioneering end-to-end full-duplex spoken dialogue model and runtime.
- **[MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o)** / **[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)** — Omnimodal LLMs supporting realtime speech interaction.
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — Foundational realtime turn-taking and backchannel prediction approach.

---

## License

This project is released under the [MIT License](LICENSE). Commercial use, modification, and redistribution are permitted.
