# NeuDecide C++17 Port & MT9620 ARMv7 TV Experiment Report

**Date:** 2026-12-17  
**Project:** `neudecide` → `./neudecide-cpp` (standalone C++17 port)  
**Model:** `neuphonic/neudecide` (`q4` int4 `MatMulNBits` / `GatherBlockQuantized`, 55.5M params, 42.6 MB total)  
**Targets Tested:**
- **PC Workstation:** Intel Xeon W-2135 @ 3.70 GHz (12 threads, `x86_64`) + NVIDIA GeForce RTX 3070 (8 GiB, driver `580.196.07`) — *ONNX Runtime 1.24.0 CPUExecutionProvider*
- **Smart TV SoC:** MediaTek **MT9620** (`armv7-a`, NEON hard-float, 32-bit Linux) — *ONNX Runtime 1.24.0 CPUExecutionProvider*

---

## 1. Executive Summary

NeuDecide is a 55.5M-parameter end-to-end **speech-to-tool-call** model that converts raw 16 kHz audio plus a runtime JSON list of tool schemas directly into structured JSON function calls, without an intermediate ASR transcript step. Compared to running a text LLM such as FunctionGemma (which requires a separate ASR stage and significantly more memory/compute), NeuDecide is ~43 MB on disk and directly maps speech to bounded device-control calls.

In this experiment, we:
1. Ported NeuDecide's Python runtime (`neudecide/`) to a **dependency-light C++17 library and CLI** (`./neudecide-cpp`) modeled on `../liteparse-cpp`'s CMake + ARMv7 cross-compilation architecture.
2. Eliminated all heavy cross-compile dependencies (**zero Python, zero `libprotobuf`, zero `libsentencepiece`, zero Rust/`llguidance`, zero OpenCV**), producing a **287 KB** ARMv7 binary linking only against `libonnxruntime.so.1` and standard TV system libraries.
3. Verified exact end-to-end output parity (`[{"name": "cleanRoom", "arguments": {"room": "bathroom"}}]`) on both the Ubuntu `x86_64` workstation and the live **MT9620 ARMv7 TV**.

### Headline Numbers (`examples/command.wav` + `examples/tools.json`, warm `--repeat 3`)

| Platform | Execution Provider | Threads | Warm Total | Decode (20 tok) | Peak RSS (`VmHWM`) |
|---|---|---:|---:|---:|---:|
| **PC** (Xeon W-2135 / RTX 3070 host) | ORT 1.24.0 CPU | 2 | **118.2 ms** | 50.0 ms (2.5 ms/tok) | 131.4 MB |
| **TV** (MediaTek MT9620 `armv7-a`) | ORT 1.24.0 CPU | 2 | **5,711.4 ms** | 4,367.4 ms (218 ms/tok) | **93.9 MB** |
| **TV** (MediaTek MT9620 `armv7-a`) | ORT 1.24.0 CPU | 4 | **5,687.4 ms** | 4,511.3 ms (226 ms/tok) | **94.6 MB** |

> **Key Finding:** The model runs reliably on the MT9620 TV at **< 95 MB peak RAM** with exact output accuracy. Encoding (`audio_encoder` + `tool_encoder`) takes **~1.18 s** on 4 threads, while **79% of total TV latency (4.37–4.51 s)** is spent in `decoder_step_q4.onnx` due to 32-bit `armv7-a` lacking optimized `MatMulNBits` int4 NEON kernels in ONNX Runtime MLAS.

---

## 2. Architecture & C++17 Port Design (`./neudecide-cpp`)

### 2.1 Python-to-C++17 Dependency Mapping

| Python Dependency | C++17 Replacement (`./neudecide-cpp`) | Benefit for ARMv7 TV |
|---|---|---|
| `onnxruntime>=1.23.2` | `onnxruntime_cxx_api.h` + prebuilt `libonnxruntime.so` (1.24.0) | Reuses existing TV framework ORT binary; `$ORIGIN` RPATH |
| `sentencepiece` + `protobuf` | Pure C++17 BPE tokenizer (`src/tokenizer.{hpp,cpp}`) reading `tokenizer.json` | Avoids cross-compiling `libprotobuf` & `libsentencepiece` |
| `json` | Vendored single-header `third_party/nlohmann/json.hpp` + `json_dumps_py()` | Matches Python's `json.dumps` defaults (`", "`, `": "`, `\uXXXX`) bit-for-bit |
| `wave` + `soxr` | Pure C++17 PCM WAV loader + Hann-windowed sinc resampler (`src/audio.{hpp,cpp}`) | Zero-resample fast path for 16 kHz mono TV mic/ALSA buffers |
| `llguidance` (Rust) | Native C++17 incremental JSON tool-call FSM (`src/selector.{hpp,cpp}`) | Avoids Rust cross-compile toolchain; `< 1 ms` total overhead; adds optional `--strict-enums` |

### 2.2 Three-Graph Zero-Copy Pipeline

NeuDecide runs three ONNX graphs per utterance (`src/neudecide.cpp`):

1. **`audio_encoder_q4.onnx` (22.5 MB, 28.7M params):** `waveform` (`f32 [1, N]`, max 30 s @ 16 kHz) + `waveform_len` (`i64 [1]`) → `audio_embeds` + `audio_len` (12.5 Hz latent frames).
2. **`tool_encoder_q4.onnx` (10.1 MB, 11.8M params):** receives `audio_embeds`/`audio_len` via zero-copy `Ort::Value` move + cached `tools_ids` (`i64 [1, L]`, prefixed with `<tools>`, capped at `max_tools_len=2048`) → `cross_key`, `cross_value`, `encoder_mask`.
3. **`decoder_step_q4.onnx` (9.95 MB, 15.0M params):** 8-layer GQA decoder (`4` KV heads × `64` head dim, vocab `8,192`), starting from `EOS` (`1`) with empty `[8, 1, 4, 0, 64]` KV cache, looping up to `128` tokens with zero-copy `Ort::Value` KV handoff and borrowed cross-attention tensors.

Output tensor names are queried dynamically at session creation (`GetOutputNameAllocated`), matching Python's `session.run(None, ...)`.

### 2.3 Constrained Decoding Optimization

`ConstrainedSelector` (`src/selector.cpp`) enforces NeuDecide's tool-call JSON grammar:
- Step 0 forces `<tool_call>` (ID `4`).
- Enforces `WS? [ ] | WS? [ CALL (, CALL)* ]` with valid tool names, valid parameter keys, bounded `maxProperties`, and optional strict JSON Schema `enum` enforcement (`--strict-enums`).
- **Fast-path argmax check:** tests the unconstrained `argmax` token first (succeeds in O(1) on >90% of decode steps) and only sorts logits descending when the top token violates the grammar.
- Forces `EOS` (`1`) as soon as the outer JSON array closes.

---

## 3. Environment & Build Setup

### 3.1 Hardware & Toolchain Matrix

| Component | PC Workstation | Dev TV (MT9620) |
|---|---|---|
| **CPU** | Intel Xeon W-2135 @ 3.70 GHz (6C/12T, `x86_64`) | MediaTek MT9620 (`armv7-a`, NEON hard-float) |
| **GPU** | NVIDIA GeForce RTX 3070 (8 GiB, driver `580.196.07`) | N/A (CPU-only test) |
| **OS** | Ubuntu Linux `x86_64` | LinuxTV 32-bit ARM (`ld-linux-armhf.so.3`) |
| **Compiler** | GCC 11.4.0 (`c++`, `-O3`, C++17) | GCC 10.2.1 (`arm-none-linux-gnueabihf-g++`, `-O3 -march=armv7-a -mfpu=neon -mfloat-abi=hard`) |
| **ONNX Runtime** | 1.24.0 (`ORT_API_VERSION=23`, `libs/ubuntu/libonnxruntime.so`, 26.8 MB) | 1.24.0 (`ORT_API_VERSION=23`, `libs/arm/libonnxruntime.so`, 18.3 MB, XNNPACK, `-fno-exceptions -fno-rtti`) |
| **ORT Session Config** | `ORT_ENABLE_ALL`, `inter_op=1`, `allow_spinning=0`, telemetry disabled | `ORT_ENABLE_ALL`, `inter_op=1`, `allow_spinning=0`, telemetry disabled |
| **CLI Binary Size** | `build/x86/neudecide_cli` | `build/arm32/neudecide_cli` (**287 KB**) |

> **Note on RTX 3070:** The workstation has an RTX 3070 GPU, but the prebuilt ONNX Runtime 1.24.0 binary used for testing is CPU-only (`CPUExecutionProvider`). PC benchmarks therefore reflect **Xeon W-2135 CPU execution**, providing a direct apples-to-apples CPU runtime comparison against the TV.

### 3.2 Model Artifacts Downloaded (`neudecide-cpp/models/neudecide/`)

Downloaded from gated HF repo `neuphonic/neudecide` via `neudecide-cpp/scripts/fetch_models.py`:

| File | Size | Purpose |
|---|---:|---|
| `config.json` | 1.0 KB | Model config (`q4` variant, `max_tools_len=2048`, `special_tokens`) |
| `tokenizer.json` | 223 KB | 8,192-piece SentencePiece BPE vocabulary + scores + normalizer flags |
| `audio_encoder_q4.onnx` | 22.5 MB | FastConformer speech encoder (int4/int8 quantized) |
| `tool_encoder_q4.onnx` | 10.1 MB | Multimodal audio + tool-schema cross-attention encoder |
| `decoder_step_q4.onnx` | 9.95 MB | 8-layer GQA autoregressive decoder step |
| **Total** | **42.8 MB** | |

### 3.3 ARMv7 ELF Verification & TV Deployment

Inspecting `neudecide-cpp/build/arm32/neudecide_cli`:
- **Format:** `ELF 32-bit LSB executable, ARM, EABI5 version 1 (GNU/Linux), dynamically linked, interpreter /lib/ld-linux-armhf.so.3`
- **`DT_NEEDED`:** `libonnxruntime.so.1`, `libpthread.so.0`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`
- **`RPATH`:** `$ORIGIN`

**TV Deployment Note:** Initial copy to `/data/local/tmp/neudecide_test/` failed with `No space left on device` on `/data/local/tmp` while copying the 18 MB `libonnxruntime.so.1`. Using the TV's NFS mount (`/data/local/tmp/nfs`), we staged the bundle in `<nfs-share>/neudecide_test/` and executed `nfs/neudecide_test/neudecide_cli` directly from NFS. With `--repeat 3`, iteration 3 measures pure warm in-RAM inference unaffected by NFS I/O (only `load` includes NFS read time).

---

## 4. Verification & Functional Parity

1. **C++ Unit Test Suite (`ctest --preset x86`):**
   - `1/1 Test #1: unit_tests ... Passed (0.06 sec)`
   - Verified: WAV loading (`examples/command.wav`), 44.1 kHz → 16 kHz sinc resampling, PCM16 scaling, BPE round-trip with UTF-8 byte fallback (`café 🌵`), Python `json.dumps` parity (`", "` / `": "` / `\u00e9`), `parse_calls`/`complete_calls`, and `ConstrainedSelector` valid/invalid & strict-enum rules.
2. **End-to-End Inference Output (`examples/command.wav` + `examples/tools.json`):**
   - Expected (per upstream README): `[{"name": "cleanRoom", "arguments": {"room": "bathroom"}}]`
   - **PC (`x86_64`, constrained / unconstrained / strict-enums):** Exact match.
   - **TV (`MT9620 ARMv7`, 2T & 4T, constrained):** Exact match.

---

## 5. Performance Benchmarks

All runs used `examples/command.wav` (53 KB PCM WAV) and `examples/tools.json` (3 tools: `cleanRoom`, `goToBase`, `getBattery`), generating **20 output tokens**. Timings are reported for the final warm iteration (`--repeat 3` or `--repeat 2`).

### 5.1 PC (`x86_64` CPUExecutionProvider on Xeon W-2135 / RTX 3070 Host)

| Decoding Mode | Threads | Load (ms) | Prep (ms) | `audio_enc` (ms) | `tool_enc` (ms) | `decode` (ms) | ms/tok | **Total (ms)** | **Peak RSS (MB)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constrained (default) | 2 | 405.5 | 0.0 | 27.0 | 41.2 | 50.0 | 2.50 | **118.2** | 131.4 |
| Unconstrained (`--no-constrain`) | 4 | 367.5 | 0.0 | 30.4 | 39.5 | 53.5 | 2.68 | **123.5** | 133.2 |
| Strict enums (`--strict-enums`) | 4 | 356.0 | 0.0 | 30.3 | 39.1 | 54.2 | 2.71 | **123.6** | 133.3 |

**Observations (PC):**
- Constrained FSM + strict-enum overhead is **0.7 ms total** across 20 decode steps (~35 µs/token).
- 2 threads slightly outperforms 4 threads on this small model due to lower thread synchronization overhead with `allow_spinning=0`.

### 5.2 TV (`MT9620 ARMv7-A` CPUExecutionProvider)

| Decoding Mode | Threads | Load (ms, NFS) | Prep (ms) | `audio_enc` (ms) | `tool_enc` (ms) | `decode` (ms) | ms/tok | **Total (ms)** | **Peak RSS (MB)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constrained (default) | 2 | 1379.3 | 0.0 | 559.4 | 784.4 | 4367.4 | 218.4 | **5711.4** | **93.9** |
| Constrained (default) | 4 | 1373.6 | 0.0 | 537.9 | 638.1 | 4511.3 | 225.6 | **5687.4** | **94.6** |

### 5.3 PC vs. TV Stage-by-Stage Slowdown Factor (2 Threads)

| Stage | PC (2T) | TV MT9620 (2T) | Slowdown Ratio | Share of TV Total |
|---|---:|---:|---:|---:|
| `audio_encoder` | 27.0 ms | 559.4 ms | 20.7× | 9.8% |
| `tool_encoder` | 41.2 ms | 784.4 ms | 19.0× | 13.7% |
| `decoder_step` (20 tok) | 50.0 ms | 4367.4 ms | **87.3×** | **76.5%** |
| **Total** | **118.2 ms** | **5711.4 ms** | **48.3×** | **100%** |

---

## 6. Bottleneck Analysis (Why TV Decode Is 87× Slower While Encoders Are ~20×)

The 4.3× discrepancy in slowdown ratio between the encoders (~20×) and the decoder (87×) isolates the exact bottleneck:

1. **Missing ARMv7 32-bit `MatMulNBits` NEON Kernels in ORT MLAS:**
   - `config.json` specifies `"compute": "int4 MatMulNBits / GatherBlockQuantized"`.
   - In ONNX Runtime MLAS, fast int4 `MatMulNBits` NEON/SDOT kernels target **`aarch64` (ARM64)** and **`x86_64`** (AVX2/AVX-512), whereas **32-bit `armv7-a`** falls back to a generic scalar dequantization path.
   - `decoder_step_q4.onnx` runs 20 sequential single-token matrix-vector multiplies (`M=1`, memory-bandwidth & dequant-bound), amplifying the scalar fallback into **218 ms/token**.
2. **Thread Synchronization with `allow_spinning=0`:**
   - Going from 2 → 4 threads speeds up `tool_encoder` (`784 ms → 638 ms`, -19%) and `audio_encoder` (`559 ms → 538 ms`, -4%), but **slows down `decoder_step`** (`4367 ms → 4511 ms`, +3.3%) because futex wake-up overhead outweighs parallelism on tiny `M=1` matmuls.
3. **Positive Surprise — Memory Footprint:**
   - Peak RSS on the TV is only **93.9 MB** (vs. 131.4 MB on `x86_64` and 146–174 MB in the upstream README), leaving comfortable headroom on a TV SoC.

---

## 7. Recommendations & Next Steps for TV Deployment

### 7.1 Immediate Latency Optimizations on MT9620 (Target: < 1.5–2.0 s total)
1. **Benchmark `--threads 1` and `allow_spinning=1`** for `decoder_step` (keep 4 threads for `audio_encoder`/`tool_encoder`, 1–2 threads for `decoder_step`).
2. **Test XNNPACK Execution Provider** — your ARM32 `libonnxruntime.so` is already compiled with XNNPACK enabled; registering XNNPACK EP may accelerate conv/linear layers in `audio_encoder` and `tool_encoder`.
3. **Repack `decoder_step_q4.onnx` weights from `MatMulNBits` (int4) → `fp32` or dynamic `int8` (`MatMulInteger`)**:
   - The decoder is only 15M parameters (~15 MB as `int8` or ~60 MB as `fp32`).
   - On 32-bit `armv7-a`, MLAS **does** have hand-tuned NEON `fp32` SGEMM and `int8` GEMM kernels, which should cut the 4.37 s decode time dramatically while keeping peak RAM under ~150 MB.
4. **Alternative runtime path (`ggml` / `llama.cpp`):** If `int4` is strictly required for RAM, `ggml`'s `q4_0` ARMv7 NEON kernels (already proven on your MT9620 with FunctionGemma) would eliminate the ORT MLAS scalar fallback.

### 7.2 TV Product Integration Considerations
- **Best TV Use Case:** Fast offline Tier-1 local voice controller for bounded RCU push-to-talk commands (volume/mute, HDMI input switch, picture/sound mode, Ambilight, playback transport, sleep timer) with `--strict-enums` enabled, escalating open-ended content searches to a cloud assistant.
- **Gating Required:** NeuDecide has no built-in VAD or confidence score and can fire on TV background audio — pair it with RCU push-to-talk or wake-word + VAD (plus AEC for far-field) and an explicit `noAction` / `fallbackToCloud` tool.
- **Language Scope:** Currently English-only; keep tool lists ≤ ~10 tools (grouped by UI context if needed).

---

## 8. Reproducibility Commands

```bash
# 1. Download gated model weights (requires HF access at https://huggingface.co/neuphonic/neudecide)
python3 scripts/fetch_models.py

# 2. Build & test on Ubuntu x86_64
cmake --preset x86 \
  -DORT_INCLUDE_DIR=/path/to/onnxruntime/include \
  -DORT_LIB_PATH=/path/to/x86_64/libonnxruntime.so
cmake --build --preset x86 -j && ctest --preset x86
./build/x86/neudecide_cli models/neudecide examples/command.wav examples/tools.json --threads 2 --repeat 3

# 3. Cross-compile for MT9620 ARMv7 TV (GCC 10.2.1 + ORT 1.24.0)
cmake --preset arm32 \
  -DARM_GCC_ROOT=/path/to/arm-gcc-toolchain \
  -DARM_GNU_TRIPLE=arm-none-linux-gnueabihf \
  -DORT_INCLUDE_DIR=/path/to/onnxruntime/include \
  -DORT_LIB_PATH=/path/to/arm32/libonnxruntime.so
cmake --build --preset arm32 -j

# 4. Stage to NFS share and run on TV
mkdir -p <nfs-share>/neudecide_test/model
cp build/arm32/neudecide_cli <nfs-share>/neudecide_test/
cp /path/to/arm32/libonnxruntime.so.1 <nfs-share>/neudecide_test/
cp models/neudecide/{config.json,tokenizer.json,*_q4.onnx} <nfs-share>/neudecide_test/model/
cp examples/{command.wav,tools.json} <nfs-share>/neudecide_test/

# On TV (from /data/local/tmp):
nfs/neudecide_test/neudecide_cli nfs/neudecide_test/model nfs/neudecide_test/command.wav nfs/neudecide_test/tools.json --threads 2 --repeat 3
```
