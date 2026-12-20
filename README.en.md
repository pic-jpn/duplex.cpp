# duplex.cpp

[日本語](README.md)

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg) ![CMake](https://img.shields.io/badge/CMake-3.18%2B-064F8C.svg) ![C ABI](https://img.shields.io/badge/ABI-Stable%20C%20API%20v1-brightgreen.svg) ![Powered by llama.cpp](https://img.shields.io/badge/Powered%20by-llama.cpp%20%2B%20mtmd-orange.svg)

**`duplex.cpp`** is a thin, ABI-stable C/C++ shim over [`llama.cpp`](https://github.com/ggml-org/llama.cpp) + `mtmd` (multimodal extension) designed for **real-time full-duplex voice interaction**.

While incrementally appending 240ms–400ms microphone audio chunks into the KV cache, it runs a 1-step **Logit Probe** to decide turn-taking actions (wait / backchannel / speak / interrupt) and immediately rolls back temporary probe tokens or interrupted speech via **partial KV-cache rollback**—all behind a **stable C ABI** (`duplex.dll` / `libduplex.so` / `libduplex.dylib`) that completely isolates host runtimes from `llama.cpp`'s internal C/C++ structs.

---

## Architecture

### 1. Component Overview (Separation of Concerns)

`duplex.cpp` sits between your host voice application and `llama.cpp` / `mtmd`, encapsulating C++ struct changes and differences across audio encoder architectures:

```mermaid
flowchart TB
    subgraph App["Host Application (Python / Rust / C#, etc.)"]
        A1["Mic Input & Speaker Management"]
        A2["Turn-Taking Logic & TTS Playback"]
    end

    subgraph Shim["duplex.cpp (duplex.dll / libduplex.so / libduplex.dylib)"]
        S1["Stable C ABI (include/duplex.h)"]
        S2["Turn Input Manager (Audio Stream / Audio Batch / Text LCP)"]
        S3["KV Rollback, Logit Probe & Sampler"]
    end

    subgraph Engine["llama.cpp + mtmd (ROCm / CUDA / Vulkan / Metal / CPU)"]
        E1["mtmd Audio Encoder (audio modes)"]
        E2["llama_context (KV Cache / Inference)"]
    end

    A1 & A2 <-->|"FFI / ctypes (opaque duplex_kv_handle*)"| S1
    S1 --> S2 & S3
    S2 <-->|"Direct C++ API"| E1
    S3 <-->|"Direct C++ API"| E2
```

### 2. 240ms Chunk Execution Sequence

During user speech, `duplex.cpp` executes the following cycle every 240ms–400ms—incrementally syncing either audio embeddings or Streaming ASR partial text (via LCP diff rollback), running a 1-step logit probe, and rolling back the probe (~50 ms/step probe latency and ~40 ms LLM TTFT measured on Gemma 4 E4B / ROCm):

```mermaid
sequenceDiagram
    participant Mic as Microphone (240ms PCM)
    participant App as Host App (+ External ASR)
    participant Shim as duplex.cpp
    participant KV as llama.cpp KV Cache

    alt Audio Modes (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_begin(seq_id=0, start_pos, step_ms=240)
    else Text Mode (TEXT_ONLY)
        App->>Shim: duplex_kv_text_begin(seq_id=0, start_pos, text_open_prefix)
    end

    loop Every 240ms chunk (while user speaks)
        Mic->>App: PCM float32 chunk
        alt AUDIO_STREAM (2): Streaming Audio Encoder (e.g. Gemma 4 E4B)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: Append only new audio embedding rows to KV tail
        else AUDIO_BATCH (1): Non-Causal Encoder (e.g. Qwen-Omni)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: seq_rm(start_pos..-1) -> re-encode accumulated PCM
        else TEXT_ONLY (0): Text-Only LLM + External Streaming ASR (e.g. Gemma 4 12B / Qwen3)
            Note over App: Update partial transcript via external Streaming ASR
            App->>Shim: duplex_kv_text_sync(partial_asr_text)
            Shim->>KV: seq_rm diverged suffix after LCP -> decode only new tail tokens
        end
        Shim-->>App: updated kv_pos

        Note over App,KV: Turn-Taking Decision (Logit Probe / shared across all 3 modes)
        App->>Shim: duplex_kv_decode_tokens(probe_tokens, start_pos=kv_pos, need_last_logit=1)
        Shim->>KV: Evaluate temporary probe tokens
        App->>Shim: duplex_kv_get_logits_subset([WAIT, BC, SPEAK, INT])
        Shim-->>App: Return only the 4 probe logits
        App->>Shim: duplex_kv_seq_rm(seq_id=0, p0=kv_pos, p1=-1)
        Shim->>KV: Roll back probe tokens immediately
    end

    Note over App,KV: SPEAK triggered -> flush trailing audio, close turn & generate reply
    alt Audio Modes (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_flush(seq_id=0, end_stream=0)
        App->>Shim: duplex_kv_audio_end(seq_id=0)
    else Text Mode (TEXT_ONLY)
        App->>Shim: duplex_kv_text_end(seq_id=0)
    end
    App->>Shim: duplex_kv_decode_tokens(turn_close_tokens, need_last_logit=1)
    loop Token generation (until EOG)
        App->>Shim: duplex_kv_sample_next(temp, top_k, seed)
        Shim-->>App: next_token_id
        App->>Shim: duplex_kv_decode_tokens([next_token_id], need_last_logit=1)
    end
```

### 3. Multi-Sequence KV Cache Isolation & Long-Running Context Management

Initializing with `n_seq_max >= 2` lets a single model context maintain two independent KV spaces simultaneously—allowing real-time monitoring of user interruptions while the assistant is speaking without corrupting the main dialogue context:

```mermaid
flowchart LR
    subgraph Seq0["seq_id = 0 : Main Dialogue KV"]
        direction LR
        P0["System Prompt"] --> U0["User Audio Embeddings / ASR Text (appended)"] --> R0["Assistant Reply Tokens"]
    end

    subgraph Seq1["seq_id = 1 : Overlap / Barge-in Monitor KV"]
        direction LR
        P1["Overlap Judge Prompt"] --> U1["Overlapping User Audio / ASR Text"] --> J1["CONTINUE / HOLD / YIELD / STEER"]
    end
```

To prevent KV overflow or partial-write corruption during long-running sessions, `duplex.cpp` tracks context budgets natively:

- **Exact KV Budget Queries**: Alongside `duplex_kv_get_n_ctx` and `duplex_kv_get_n_ctx_seq`, `duplex_kv_get_seq_remaining(h, seq_id, current_pos)` reports the true remaining KV slot budget—accounting for M-RoPE media spans (`n_tokens > n_pos`) as well as cross-sequence occupancy when `kv_unified = 1` is enabled via `duplex_kv_create_ex`.
- **Chunked Decode & Atomic Rollback**: Token/embedding batches larger than `n_batch` are split automatically; if any chunk fails or exceeds capacity, partial writes at `>= start_pos` are rolled back via `seq_rm` so no position holes remain in the KV cache.
- **Synchronized Turn Tracking**: `duplex_kv_memory_clear`, `duplex_kv_seq_rm`, and `duplex_kv_state_seq_load` automatically keep active audio stream state, LCP text state, and M-RoPE slot accounting synchronized with the underlying KV memory.

### 4. Automatic 3-Mode Input Detection (Capability-Driven)

Without hardcoding model names, `duplex_kv_create()` inspects whether `mmproj_path` was supplied along with `mtmd_support_audio()` / `mtmd_support_audio_stream()`, exposing the resolved mode via `duplex_kv_get_input_mode()`:

| Mode (`duplex_kv_input_mode`) | Detection Rule | Example Models | KV Sync API |
|---|---|---|---|
| **`DUPLEX_KV_INPUT_AUDIO_STREAM` (2)** | Audio `mmproj` + streaming supported | Gemma 4 E4B (Causal Streaming Encoder) | `duplex_kv_audio_*` (incremental embeddings / $O(1)$) |
| **`DUPLEX_KV_INPUT_AUDIO_BATCH` (1)** | Audio `mmproj` + non-streaming | Qwen-Omni / Ultravox (Non-Causal Encoder) | `duplex_kv_audio_*` (PCM accumulate + re-encode) |
| **`DUPLEX_KV_INPUT_TEXT_ONLY` (0)** | No `mmproj` or non-audio `mmproj` | **Any text-only GGUF LLM** (Gemma 4 12B, Qwen3 8B, Llama, etc.) | `duplex_kv_text_*` (**LCP Longest Common Prefix diff rollback + append** from external Streaming ASR) |

`duplex_kv_text_begin / duplex_kv_text_sync / duplex_kv_text_end` tokenizes each partial ASR hypothesis with `parse_special=false`, computes the Longest Common Prefix (LCP) against the prior turn tokens, rolls back only the diverged suffix via `seq_rm`, and decodes only the new tail tokens.
On initialization (`duplex_kv_create`), the shim also decodes 2 dummy tokens to empirically probe `seq_remove`, `partial_rollback`, and `state_snapshot` support before clearing the cache.

---

## Adding a still image to a conversation

Vision support is independent of the three input modes. With a vision-only `mmproj`, `duplex_kv_get_input_mode()` returns `TEXT_ONLY` and `duplex_kv_supports_vision(h)` returns 1.

1. Convert the image to packed RGB24 on the host (top row first, no row padding, 1–4096 pixels per side).
2. If audio or text synchronization is active on this sequence, finish the last sync and call `duplex_kv_audio_end` or `duplex_kv_text_end`.
3. Call `duplex_kv_image_rgb(h, seq_id, pos, rgb, width, height)` where the chat template expects an image. mtmd inserts the image markers. Use the returned position to decode the question or assistant prefix before sampling.

Stop on a negative return value. On evaluation failure (`-7`), the shim automatically rolls back partial writes at `>= current_pos`, though callers should still restore or clear the sequence if higher-level turn state diverged. For M-RoPE models (where an image consumes more KV slots than temporal positions), `duplex_kv_get_seq_remaining` reflects the extra slots consumed. The [SmolVLM smoke test](tests/image_rgb.c) sends red and blue images to separate sequences.

---

## Design Rationale

### 1. Why a thin C/C++ shim instead of direct Python `ctypes`?
`llama.cpp` evolves rapidly; C structs like `llama_model_params`, `llama_context_params`, `llama_batch`, and `mtmd_context_params` change frequently. Mirroring those structs manually in Python `ctypes.Structure` leads to silent memory corruption or crashes whenever upstream adds a field, and cross-OS alignment is brittle. `duplex.cpp` compiles directly against `llama.h` / `mtmd.h` and exports only an opaque handle (`duplex_kv_handle *`) and primitive types.

### 2. Why direct in-process KV control instead of `llama-server` (HTTP)?
Standard OpenAI-compatible HTTP endpoints cannot perform low-latency full-duplex KV operations:
- Incrementally appending 240ms–400ms audio chunks into a live KV cache
- Running a 1-step logit probe per chunk and immediately rolling back the probe token
- Instant KV rollback and steering on mid-speech user interruptions (HOLD / YIELD / STEER)

### 3. Why unify Streaming and Re-encode behind one API?
Encapsulating PCM accumulation and rollback-reencode inside the C++ shim keeps high-level turn-taking and dialogue logic completely model-agnostic across both causal and non-causal audio encoders.

### 4. Why a separate repository?
- Keeps `duplex.cpp` a minimal, focused C++ codebase (1 header + 1 source file)
- Decouples `llama.cpp` version tracking and native CI/binary builds from host applications
- Reusable from Python, Rust, Go, C#, or C++ via standard C FFI

---

## Usage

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

# 1. Verify ABI version
lib.duplex_kv_api_version.restype = ctypes.c_int32
assert lib.duplex_kv_api_version() == 1

# 2. Create handle (load GGUF model + mmproj)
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
    2,     # n_seq_max (seq_id=0: dialogue, seq_id=1: overlap monitor)
    99,    # n_gpu_layers
    1,     # swa_full (recommended = 1 for reliable partial KV rollback)
    0,     # verbose
    err,
    len(err),
)
if not h:
    raise RuntimeError(err.value.decode("utf-8", "replace"))

# 3. Begin audio turn -> push 240ms PCM chunks -> end turn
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

pos = lib.duplex_kv_audio_begin(h, 0, 0, 240, b"")
n_rows = ctypes.c_int32(0)
pcm_chunk = (ctypes.c_float * 3840)()  # 16kHz * 0.24s = 3840 samples
pos = lib.duplex_kv_audio_push_and_sync(h, 0, pcm_chunk, 3840, pos, ctypes.byref(n_rows))

# 4. Cleanup
lib.duplex_kv_audio_end(h, 0)
lib.duplex_kv_destroy(h)
```

### Minimal C / C++ Example

```c
#include "duplex.h"
#include <stdio.h>

int main(void) {
    char err[512] = {0};
    duplex_kv_handle * h = duplex_kv_create(
        "gemma4-e4b.gguf",
        "mmproj-gemma4-e4b.gguf",
        "./llama-bin",
        6144, 2, 99, 1, 0,
        err, sizeof(err));
    if (!h) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }

    printf("sr=%d stream=%d n_ctx=%d n_ctx_seq=%d partial_rollback=%d snapshot=%d\n",
        duplex_kv_get_sample_rate(h),
        duplex_kv_supports_audio_stream(h),
        duplex_kv_get_n_ctx(h),
        duplex_kv_get_n_ctx_seq(h),
        duplex_kv_supports_partial_rollback(h),
        duplex_kv_supports_state_snapshot(h));

    duplex_kv_destroy(h);
    return 0;
}
```

---

## C API Overview

See [include/duplex.h](include/duplex.h) for full declarations.

| Category | Functions |
|---|---|
| **ABI Version** | `duplex_kv_api_version` |
| **Lifecycle** | `duplex_kv_create_params_default`, `duplex_kv_create_ex`, `duplex_kv_create`, `duplex_kv_destroy` |
| **Capabilities / Context** | `duplex_kv_get_input_mode`, `duplex_kv_get_sample_rate`, `duplex_kv_supports_audio_stream`, `duplex_kv_supports_vision`, `duplex_kv_supports_seq_remove`, `duplex_kv_supports_partial_rollback`, `duplex_kv_supports_state_snapshot`, `duplex_kv_get_n_vocab`, `duplex_kv_get_n_embd`, `duplex_kv_get_n_ctx`, `duplex_kv_get_n_ctx_seq`, `duplex_kv_get_n_batch`, `duplex_kv_get_n_ubatch`, `duplex_kv_get_n_seq_max`, `duplex_kv_get_kv_unified`, `duplex_kv_get_meta_str`, `duplex_kv_get_default_media_marker` |
| **Tokenization** | `duplex_kv_tokenize`, `duplex_kv_token_to_piece`, `duplex_kv_is_eog` |
| **KV / Budget / Snapshots** | `duplex_kv_memory_clear`, `duplex_kv_seq_rm`, `duplex_kv_get_seq_pos_min`, `duplex_kv_get_seq_pos_max`, `duplex_kv_get_seq_remaining`, `duplex_kv_state_seq_size`, `duplex_kv_state_seq_save`, `duplex_kv_state_seq_load` |
| **Decode / Sampling** | `duplex_kv_decode_tokens`, `duplex_kv_get_logits_subset`, `duplex_kv_sample_next`, `duplex_kv_sample_next_biased` |
| **Audio Turn** | `duplex_kv_audio_begin`, `duplex_kv_audio_push_and_sync`, `duplex_kv_audio_flush`, `duplex_kv_audio_end` |
| **Still image** | `duplex_kv_supports_vision`, `duplex_kv_image_rgb` |
| **Text Turn (LCP Diff)** | `duplex_kv_text_begin`, `duplex_kv_text_sync`, `duplex_kv_text_end` |

---

## Building

### Prerequisites
- C++17 compiler (Windows: Visual Studio 2022+ / MSVC; Linux: GCC / Clang; macOS: Apple Clang)
- CMake 3.18+ (Ninja recommended)
- `llama.cpp` headers (`include/`, `ggml/include/`, `tools/mtmd/`) and shared libraries from the **exact same commit**

### Windows (against prebuilt `llama.cpp` release DLLs)

1. **Fetch matching `llama.cpp` headers (sparse checkout)**
   ```powershell
   git init third_party/llama.cpp
   git -C third_party/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
   git -C third_party/llama.cpp config core.sparseCheckout true
   Set-Content third_party/llama.cpp/.git/info/sparse-checkout -Value @("include/", "ggml/include/", "tools/mtmd/")
   git -C third_party/llama.cpp fetch --depth 1 --filter=blob:none origin <FULL_COMMIT_SHA>
   git -C third_party/llama.cpp checkout FETCH_HEAD
   ```

2. **Generate MSVC `.lib` import libraries from DLLs**
   ```powershell
   .\scripts\gen_import_libs.ps1 `
     -DllDir "C:\path\to\llama-prebuilt" `
     -OutDir ".\build\import_libs"
   ```

3. **Configure & build from a Visual Studio Developer Prompt (x64)**
   ```powershell
   cmake -S . -B build -G Ninja `
     -DCMAKE_BUILD_TYPE=Release `
     -DLLAMA_CPP_DIR=".\third_party\llama.cpp" `
     -DLLAMA_BUILD_DIR=".\build\import_libs"

   cmake --build build
   ```

This produces `build/duplex.dll`.

### Linux / macOS (against a local `llama.cpp` build)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="/path/to/llama.cpp" \
  -DLLAMA_BUILD_DIR="/path/to/llama.cpp/build"

cmake --build build
```

This produces `build/libduplex.so` (Linux) or `build/libduplex.dylib` (macOS).

---

## Usage Notes & Caveats

1. **Match `llama.cpp` headers and runtime binaries**: Always compile against headers from the same `llama.cpp` commit as your runtime `llama`/`mtmd`/`ggml` libraries, and rebuild whenever upgrading `llama.cpp`.
2. **Windows OpenMP runtime conflict (`OMP: Error #15`)**: Loading `numpy`/`PyTorch` (`libiomp5md.dll`) and `llama.cpp` (`libomp.dll`) in the same Python process on Windows can abort with `OMP: Error #15`. Run the inference server in a separate stdlib-only process, or set `KMP_DUPLICATE_LIB_OK=TRUE` before startup.
3. **Thread safety**: A `duplex_kv_handle *` instance is **not** thread-safe; serialize calls with an external mutex if shared across threads.
4. **SWA models & `swa_full`**: For Sliding Window Attention models (e.g., Gemma 4), `swa_full = 1` is required for arbitrary-horizon partial KV rollback in long-running sessions (`duplex_kv_supports_partial_rollback()` returns `0` when `swa_full = 0` on SWA models).
5. **Streaming audio marker deduplication & tail flush**: In `AUDIO_STREAM` mode, `mtmd_audio_stream` emits the model's audio-begin marker (e.g., `<|audio>`) automatically on the first step; if `audio_open_prefix` already ends with that marker, `duplex_kv_audio_begin` deduplicates it automatically. Call `duplex_kv_audio_flush` before `duplex_kv_audio_end` to flush any trailing sub-step audio (`< step_ms`) into KV.
6. **Non-streaming audio models (Mode 2) cost & buffer cap**: Because Mode 2 re-encodes accumulated utterance audio on each sync, use a larger `step_ms` (e.g., `480`–`640 ms`) to keep latency bounded. Accumulated PCM is capped at 60 seconds by default (`duplex_kv_create_params.max_audio_batch_sec`) and validated against remaining KV budget prior to rollback.
7. **`duplex_kv_token_to_piece` output buffer**: The written UTF-8 bytes are **not** NUL-terminated; slice using the returned byte count (negative values indicate insufficient buffer size or error).
8. **Models & runtime libraries are not bundled**: GGUF models, `mmproj` weights, and `llama.cpp` backend DLLs/SOs must be supplied separately at runtime. See [tests/kv_context_safety.c](tests/kv_context_safety.c) and [tests/image_rgb.c](tests/image_rgb.c) for regression and smoke tests.

---

## References & Related Projects

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — Core GGUF inference engine and `mtmd` multimodal audio encoder foundation that `duplex.cpp` builds upon.
- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** / **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — High-performance native ASR and TTS projects in the ggml ecosystem.
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — Pioneering end-to-end full-duplex spoken dialogue model and runtime.
- **[MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o)** / **[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)** — Notable omni-modal LLMs supporting real-time audio interaction.
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — Foundational work on real-time turn-taking and backchannel timing prediction.
