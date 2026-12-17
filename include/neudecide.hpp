#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace neudecide {

struct Config {
    int threads = 0;                 // 0 = auto encoder intra-op threads (min(hardware_concurrency, 4))
    int decoder_threads = 0;         // 0 = auto decoder intra-op threads (1 if !allow_spinning, else min(threads, 2))
    bool allow_spinning = false;     // false = low CPU contention (TV-friendly); true = spin-wait for lower latency
    std::string variant = "q4";      // selects config.json["variants"][variant]
    bool constrained = true;         // enforce valid JSON tool-call grammar
    bool strict_enums = false;       // optional: also enforce JSON Schema enum values in FSM
    int max_new_tokens = 0;          // 0 = config.json["max_answer_len"] (128)
};

struct ToolCall {
    std::string name;
    std::string arguments_json;      // JSON object string for arguments
};

struct Timings {
    double audio_prep_ms = 0.0;
    double audio_enc_ms  = 0.0;
    double tool_enc_ms   = 0.0;
    double decode_ms     = 0.0;
    double total_ms      = 0.0;
    int    output_tokens = 0;
};

class NeuDecideEngine {
public:
    explicit NeuDecideEngine(const std::string& model_dir, const Config& cfg = {});
    ~NeuDecideEngine();

    NeuDecideEngine(const NeuDecideEngine&) = delete;
    NeuDecideEngine& operator=(const NeuDecideEngine&) = delete;

    /// WAV file path + JSON array string of tool definitions -> parsed tool calls.
    /// Thread-safe: multiple threads may call generate_* concurrently on the same engine.
    std::vector<ToolCall> generate_from_wav(const std::string& wav_path,
                                            const std::string& tools_json,
                                            Timings* timings = nullptr);

    /// Interleaved int16 PCM buffer (e.g. TV RCU / ALSA capture) -> parsed tool calls.
    std::vector<ToolCall> generate_from_pcm16(const int16_t* samples,
                                              size_t num_frames,
                                              int channels,
                                              int sample_rate,
                                              const std::string& tools_json,
                                              Timings* timings = nullptr);

    /// Mono float32 samples in [-1, 1] -> parsed tool calls.
    std::vector<ToolCall> generate_from_f32(const float* mono_samples,
                                            size_t num_samples,
                                            int sample_rate,
                                            const std::string& tools_json,
                                            Timings* timings = nullptr);

    /// Raw token IDs (EOS excluded) for parity verification / debugging.
    std::vector<int64_t> generate_ids_from_f32(const float* mono_samples,
                                               size_t num_samples,
                                               int sample_rate,
                                               const std::string& tools_json,
                                               Timings* timings = nullptr);

    /// Raw decoded answer text (JSON list of calls).
    std::string decode_ids(const std::vector<int64_t>& ids) const;

    int sample_rate() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Parse a complete JSON list of {"name", "arguments"} calls; returns empty on error.
std::vector<ToolCall> parse_calls(const std::string& text);

/// Recover calls written out in full before a JSON list was cut off at max_new_tokens.
std::vector<ToolCall> complete_calls(const std::string& text);

} // namespace neudecide
