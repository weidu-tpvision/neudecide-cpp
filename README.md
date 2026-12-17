# neudecide-cpp

Standalone, zero-protobuf, zero-Rust, zero-OpenCV **C++17** port of [NeuDecide](https://github.com/neuphonic/neudecide) running on **ONNX Runtime**, targeting Linux `x86_64`, `aarch64`, and embedded **`armv7-a` NEON hard-float** devices (such as Linux Smart TVs).

- **Minimal runtime dependencies:** only `libonnxruntime.so.1` + standard C/C++ system libraries (`libstdc++`, `libpthread`, `libm`, `libc`).
- **Self-contained C++17 modules:** pure C++17 SentencePiece BPE tokenizer (`tokenizer.json`), PCM/float32 WAV loader + 16 kHz windowed-sinc resampler, zero-copy `Ort::Value` 3-graph inference pipeline, and a fast native JSON tool-call FSM constrained decoder (with optional `--strict-enums`).
- **No Python runtime needed at inference time.**

---

## Prerequisites

- **C++17 compiler** (GCC 10+ or Clang) and **CMake >= 3.20**
- **ONNX Runtime >= 1.23.2** C/C++ headers (`onnxruntime_c_api.h`, `onnxruntime_cxx_api.h`) and shared library (`libonnxruntime.so`)
  - Download an official release archive from [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases) (e.g. `onnxruntime-linux-x64-*.tgz`) and extract it to `neudecide-cpp/third_party/onnxruntime/` (so `third_party/onnxruntime/include/onnxruntime_cxx_api.h` and `third_party/onnxruntime/lib/libonnxruntime.so` exist), **or** pass `-DORT_INCLUDE_DIR=... -DORT_LIB_PATH=...` to CMake.
- **Python 3.10+** (standard library only — **no `pip` packages required**) for `scripts/fetch_models.py` to download the model weights from Hugging Face Hub.
  - *(Optional)* If you also want to run the upstream Python package for comparison, install it with `pip install neudecide` (requires Python 3.10–3.13).

---

## 1. Download Model Weights

`neuphonic/neudecide` is a gated model on Hugging Face:

1. Request / accept access at <https://huggingface.co/neuphonic/neudecide>.
2. Provide your Hugging Face token via `HF_TOKEN`, `--token`, or an existing `~/.cache/huggingface/token` (from `hf auth login`).
3. Download `config.json`, `tokenizer.json`, and the `q4` ONNX graphs (~43 MB total):

```bash
cd neudecide-cpp
python3 scripts/fetch_models.py
```

Files are saved under `models/neudecide/` (git-ignored).

---

## 2. Build & Test on Linux (`x86_64`)

If you extracted ONNX Runtime into `third_party/onnxruntime/`:

```bash
cmake --preset x86
cmake --build --preset x86 -j
ctest --preset x86
```

Or specify explicit ONNX Runtime paths:

```bash
cmake --preset x86 \
  -DORT_INCLUDE_DIR=/path/to/onnxruntime/include \
  -DORT_LIB_PATH=/path/to/onnxruntime/lib/libonnxruntime.so
cmake --build --preset x86 -j
ctest --preset x86
```

---

## 3. Run the CLI

```bash
./build/x86/neudecide_cli models/neudecide examples/command.wav examples/tools.json --threads 2 --repeat 3
```

Expected output:

```json
[
  {
    "arguments": {
      "room": "bathroom"
    },
    "name": "cleanRoom"
  }
]
```

Per-stage latency (`load`, `prep`, `audio_enc`, `tool_enc`, `decode`, `total`) and peak RSS (`VmHWM`) are printed to `stderr`.

### CLI Options

| Flag | Description |
|---|---|
| `--variant NAME` | Variant from `config.json` (default: `q4`) |
| `--threads N` | ONNX Runtime encoder intra-op thread count (default: `min(hardware_concurrency, 4)`) |
| `--decoder-threads N` | ONNX Runtime decoder intra-op thread count (default: `1`, or `2` with `--allow-spinning`) |
| `--allow-spinning` | Enable ONNX Runtime thread spin-waiting for lower latency on dedicated hosts |
| `--no-constrain` | Disable grammar-constrained decoding (raw greedy argmax) |
| `--strict-enums` | Also enforce JSON Schema `enum` values inside the C++ grammar FSM |
| `--repeat N` | Run inference `N` times and report timings for the final warm run |
| `--json-only` | Suppress timing/RSS summary on `stderr` |

---

## 4. Cross-Compile for ARMv7-A Linux (`arm32`)

Provide your ARMv7 cross-toolchain (`CROSS_COMPILE` or `-DARM_GCC_ROOT=... -DARM_GNU_TRIPLE=...`) and target `libonnxruntime.so` (`>= 1.23.2`):

```bash
cmake --preset arm32 \
  -DARM_GCC_ROOT=/path/to/arm-gcc-toolchain \
  -DARM_GNU_TRIPLE=arm-none-linux-gnueabihf \
  -DORT_INCLUDE_DIR=/path/to/onnxruntime/include \
  -DORT_LIB_PATH=/path/to/arm32/libonnxruntime.so
cmake --build --preset arm32 -j
```

*(If `arm-linux-gnueabihf-g++` is already on `PATH`, you can omit `-DARM_GCC_ROOT` and `-DARM_GNU_TRIPLE`.)*

Deploy `build/arm32/neudecide_cli`, `libonnxruntime.so.1`, `models/neudecide/`, and your audio/tools files into the same directory on the target device. The binary sets `RPATH=$ORIGIN`, so no `LD_LIBRARY_PATH` is needed:

```sh
./neudecide_cli ./neudecide ./command.wav ./tools.json --threads 2 --repeat 3
```

---

## 5. C++ Library Usage

Link against `neudecide::neudecide` (static library `libneudecide.a`):

```cpp
#include "neudecide.hpp"

neudecide::Config cfg;
cfg.threads = 2;
cfg.constrained = true;
cfg.strict_enums = true; // optional: enforce enum values in FSM

neudecide::NeuDecideEngine engine("models/neudecide", cfg);
neudecide::Timings timings;

// From WAV file, or directly from raw 16 kHz int16 PCM mic buffers:
auto calls = engine.generate_from_wav("command.wav", tools_json, &timings);
// auto calls = engine.generate_from_pcm16(pcm_ptr, num_frames, channels, 16000, tools_json, &timings);
```

---

## Performance & Benchmark Report

See [docs/NEUDECIDE_CPP_TV_REPORT.md](docs/NEUDECIDE_CPP_TV_REPORT.md) for detailed `x86_64` PC vs. ARMv7-A Smart TV (`MT9620`) timings, peak RSS measurements, and bottleneck analysis.

## License

- C++ source code in `neudecide-cpp/` is licensed under **Apache-2.0** (matching upstream NeuDecide).
- Vendored `third_party/nlohmann/json.hpp` is licensed under the **MIT License**.
- Model weights from `neuphonic/neudecide` are governed by their Hugging Face repository terms.
