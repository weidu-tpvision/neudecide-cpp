#include "audio.hpp"
#include "neudecide.hpp"
#include "nlohmann/json.hpp"
#include "selector.hpp"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void push_u16_le(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_u32_le(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

nlohmann::json make_toy_tokenizer_spec() {
    // Minimal SentencePiece BPE spec with byte fallback + user-defined symbols
    nlohmann::json pieces = nlohmann::json::array();
    pieces.push_back({"<pad>", 0.0, "CONTROL"});
    pieces.push_back({"</s>", 0.0, "CONTROL"});
    pieces.push_back({"<s>", 0.0, "CONTROL"});
    pieces.push_back({"<unk>", 0.0, "UNKNOWN"});
    pieces.push_back({"<tool_call>", 0.0, "USER_DEFINED"});
    pieces.push_back({"<tools>", 0.0, "USER_DEFINED"});
    // All 256 byte fallback pieces (ids 6..261)
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        pieces.push_back({std::string(buf), 0.0, "BYTE"});
    }
    // Common ASCII single chars & merges
    const std::vector<std::pair<std::string, float>> extras = {
        {"\xE2\x96\x81", -1.0f},
        {"[", -1.0f},
        {"]", -1.0f},
        {"{", -1.0f},
        {"}", -1.0f},
        {"\"", -1.0f},
        {":", -1.0f},
        {",", -1.0f},
        {"0", -1.0f},
        {"1", -1.0f},
        {"2", -1.0f},
        {"3", -1.0f},
        {"a", -1.0f},
        {"b", -1.0f},
        {"c", -1.0f},
        {"d", -1.0f},
        {"e", -1.0f},
        {"f", -1.0f},
        {"g", -1.0f},
        {"h", -1.0f},
        {"i", -1.0f},
        {"l", -1.0f},
        {"m", -1.0f},
        {"n", -1.0f},
        {"o", -1.0f},
        {"r", -1.0f},
        {"s", -1.0f},
        {"t", -1.0f},
        {"u", -1.0f},
        {"w", -1.0f},
        {"x", -1.0f},
        {"y", -1.0f},
        {"\xE2\x96\x81[", -0.5f},
        {"name", -0.2f},
        {"arguments", -0.1f},
    };
    for (const auto& kv : extras) {
        pieces.push_back({kv.first, kv.second, "NORMAL"});
    }
    return {
        {"model_type", "bpe"},
        {"unk_id", 3},
        {"byte_fallback", true},
        {"add_dummy_prefix", true},
        {"remove_extra_whitespaces", true},
        {"escape_whitespaces", true},
        {"pieces", pieces},
    };
}

void test_audio(const std::filesystem::path& examples_dir) {
    // 1. Real example WAV
    auto wav_path = examples_dir / "command.wav";
    if (std::filesystem::exists(wav_path)) {
        auto buf = neudecide::load_wav(wav_path.string());
        check(!buf.samples.empty(), "command.wav should have samples");
        check(buf.sample_rate > 0, "command.wav sample_rate > 0");
        auto resampled = neudecide::resample_sinc(buf.samples.data(), buf.samples.size(), buf.sample_rate, 16000);
        check(!resampled.empty(), "resampled command.wav non-empty");
    }

    // 2. Resample length & boundary DC preservation (44100 -> 16000 and 48000 -> 16000)
    std::vector<float> sig(44100, 0.25f);
    auto rs = neudecide::resample_sinc(sig.data(), sig.size(), 44100, 16000);
    check(rs.size() == 16000, "resample 44100 -> 16000 produces 16000 samples");
    check(std::abs(rs[0] - 0.25f) < 1e-3f && std::abs(rs[8000] - 0.25f) < 1e-3f &&
              std::abs(rs.back() - 0.25f) < 1e-3f,
          "DC level preserved at center and boundaries after 44.1k->16k resampling");

    // 48 kHz -> 16 kHz 440 Hz sine wave fidelity
    std::vector<float> sine48(4800, 0.0f);
    constexpr float kTwoPi = 6.28318530718f;
    for (size_t i = 0; i < sine48.size(); ++i) {
        sine48[i] = 0.5f * std::sin(kTwoPi * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    auto sine16 = neudecide::resample_sinc(sine48.data(), sine48.size(), 48000, 16000);
    check(sine16.size() == 1600, "resample 48000 -> 16000 produces 1600 samples");
    float max_err = 0.0f;
    for (size_t i = 32; i + 32 < sine16.size(); ++i) {
        float expected = 0.5f * std::sin(kTwoPi * 440.0f * static_cast<float>(i) / 16000.0f);
        max_err = std::max(max_err, std::abs(sine16[i] - expected));
    }
    check(max_err < 1e-3f, "48k -> 16k polyphase sine max error < 1e-3 (got " + std::to_string(max_err) + ")");

    // 3. PCM16 scaling + input validation
    int16_t pcm[3] = {0, 16384, -32768};
    auto f = neudecide::pcm16_to_mono_f32(pcm, 3, 1);
    check(std::abs(f[0] - 0.0f) < 1e-6f && std::abs(f[1] - 0.5f) < 1e-6f && std::abs(f[2] - (-1.0f)) < 1e-6f,
          "pcm16_to_mono_f32 scaling");

    bool caught_bad_sr = false;
    try {
        (void)neudecide::resample_sinc(sig.data(), sig.size(), 0, 16000);
    } catch (const std::invalid_argument&) {
        caught_bad_sr = true;
    }
    check(caught_bad_sr, "resample_sinc rejects zero sample_rate");

    // 4. WAVE_FORMAT_EXTENSIBLE (0xFFFE) + 0xFFFFFFFF streaming data chunk size clamp
    std::vector<uint8_t> ext_wav;
    ext_wav.insert(ext_wav.end(), {'R', 'I', 'F', 'F'});
    push_u32_le(ext_wav, 0xFFFFFFFFu); // streaming RIFF size
    ext_wav.insert(ext_wav.end(), {'W', 'A', 'V', 'E'});
    ext_wav.insert(ext_wav.end(), {'f', 'm', 't', ' '});
    push_u32_le(ext_wav, 40);          // 40-byte extensible fmt chunk
    push_u16_le(ext_wav, 0xFFFEu);     // WAVE_FORMAT_EXTENSIBLE
    push_u16_le(ext_wav, 1);           // 1 channel
    push_u32_le(ext_wav, 16000);       // 16000 Hz
    push_u32_le(ext_wav, 32000);       // byte rate
    push_u16_le(ext_wav, 2);           // block align
    push_u16_le(ext_wav, 16);          // bits per sample
    push_u16_le(ext_wav, 22);          // cbSize
    push_u16_le(ext_wav, 16);          // wValidBitsPerSample
    push_u32_le(ext_wav, 4);           // dwChannelMask
    push_u16_le(ext_wav, 1);           // SubFormat = PCM (1)
    const uint8_t guid_tail[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                                   0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
    ext_wav.insert(ext_wav.end(), guid_tail, guid_tail + 14);
    ext_wav.insert(ext_wav.end(), {'d', 'a', 't', 'a'});
    push_u32_le(ext_wav, 0xFFFFFFFFu); // streaming data chunk size (tests 32-bit overflow clamp)
    push_u16_le(ext_wav, 16384u);      // +0.5f
    push_u16_le(ext_wav, static_cast<uint16_t>(-16384)); // -0.5f

    auto tmp_wav = std::filesystem::temp_directory_path() / "neudecide_ext_test.wav";
    {
        std::ofstream out(tmp_wav, std::ios::binary);
        out.write(reinterpret_cast<const char*>(ext_wav.data()), static_cast<std::streamsize>(ext_wav.size()));
    }
    auto ext_buf = neudecide::load_wav(tmp_wav.string());
    std::filesystem::remove(tmp_wav);
    check(ext_buf.sample_rate == 16000 && ext_buf.samples.size() == 2 &&
              std::abs(ext_buf.samples[0] - 0.5f) < 1e-5f &&
              std::abs(ext_buf.samples[1] - (-0.5f)) < 1e-5f,
          "WAVE_FORMAT_EXTENSIBLE + 0xFFFFFFFF streaming chunk size loaded safely");
}

void test_tokenizer_and_json_dumps() {
    auto tok = neudecide::BpeTokenizer::from_json(make_toy_tokenizer_spec());

    // Roundtrip ASCII, UTF-8 byte fallback, and spaces adjacent to user-defined tokens
    for (const char* raw : {
             "name arguments",
             "caf\xC3\xA9 \xF0\x9F\x8C\xB5",
             "[]",
             "name <tool_call> arguments",
             "<tool_call> arguments",
         }) {
        std::string s(raw);
        auto ids = tok.encode(s);
        check(!ids.empty(), "encode non-empty for: " + s);
        check(tok.decode(ids) == s, "roundtrip decode mismatch for: '" + s + "' (got '" + tok.decode(ids) + "')");
    }

    // Python json.dumps formatting + insertion key-order parity via ordered_json
    auto ordered = nlohmann::ordered_json::parse("{\"z\": 1, \"b\": \"caf\\u00e9\", \"a\": true}");
    std::string dumped = neudecide::json_dumps_py(ordered);
    check(dumped == "{\"z\": 1, \"b\": \"caf\\u00e9\", \"a\": true}",
          "json_dumps_py ordered_json key-order/escape mismatch: " + dumped);
}

void test_parse_and_complete_calls() {
    auto c1 = neudecide::parse_calls("[{\"name\": \"getTime\", \"arguments\": {}}]");
    check(c1.size() == 1 && c1[0].name == "getTime", "parse_calls valid");

    auto c2 = neudecide::complete_calls("[{\"name\": \"a\", \"arguments\": {}}, {\"name\": \"b\", \"argu");
    check(c2.size() == 1 && c2[0].name == "a", "complete_calls recovers first complete call");

    auto c3 = neudecide::complete_calls("[{\"name\": \"a\", \"argu");
    check(c3.empty(), "complete_calls returns empty when no call finished");

    auto c4 = neudecide::complete_calls(" [ {\"name\" : \"a\", \"arguments\": {\"x\": [1, 2]}} ,\n {\"name\": \"b\", \"arguments\": {}}, {");
    check(c4.size() == 2 && c4[0].name == "a" && c4[1].name == "b", "complete_calls recovers two calls");
}

void test_constrained_selector() {
    auto tok = neudecide::BpeTokenizer::from_json(make_toy_tokenizer_spec());
    nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"([
        {
            "name": "getWeather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Paris", "London"]},
                    "days": {"type": "integer", "enum": [1, 10]}
                },
                "required": ["city"]
            }
        },
        {
            "name": "setMute",
            "parameters": {
                "type": "object",
                "properties": {
                    "muted": {"type": "boolean", "enum": [true, false]}
                }
            }
        },
        {
            "name": "getTime",
            "parameters": {"type": "object", "properties": {}}
        }
    ])");
    auto specs = neudecide::extract_tool_specs(tools);
    std::unordered_set<int64_t> specials = {0, 1, 2, 3, 4, 5};

    neudecide::ConstrainedSelector sel(tok, specs, 4, 1, specials, /*strict_enums=*/false);
    check(sel.accepts_text("[]"), "accepts []");
    check(sel.accepts_text("[{\"name\": \"getTime\", \"arguments\": {}}]"), "accepts getTime");
    check(sel.accepts_text("[{\"name\": \"setMute\", \"arguments\": {}}]"), "accepts empty args when none required");
    check(sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"days\": 3, \"city\": \"Paris\"}}]"),
          "accepts getWeather any key order");
    check(sel.accepts_text("[{\"name\":\"getWeather\",\"arguments\":{\"city\":\"Berlin\",\"days\":-1.5e3}}]"),
          "accepts free-form value when strict_enums=false");

    check(!sel.accepts_text("[{\"name\": \"getNews\", \"arguments\": {}}]"), "rejects unknown tool");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"units\": 1}}]"), "rejects unknown key");
    check(!sel.accepts_text("[{\"name\": \"getTime\", \"arguments\": {\"x\": 1}}]"), "rejects args on 0-arg tool");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\", \"city\": \"London\"}}]"),
          "rejects duplicate parameter key");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {}}]"),
          "rejects empty arguments when required key missing");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"days\": 3}}]"),
          "rejects arguments missing required key 'city'");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": Paris}}]"), "rejects unquoted string");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\"}}"), "rejects incomplete");

    // Strict enum mode (strings, shared-prefix integers [1, 10], and booleans)
    neudecide::ConstrainedSelector sel_strict(tok, specs, 4, 1, specials, /*strict_enums=*/true);
    check(sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\"}}]"),
          "strict_enums accepts listed string enum");
    check(!sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Berlin\"}}]"),
          "strict_enums rejects unlisted string enum");
    check(sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\", \"days\": 1}}]"),
          "strict_enums accepts integer enum 1");
    check(sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\", \"days\": 10}}]"),
          "strict_enums accepts shared-prefix integer enum 10");
    check(!sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\", \"days\": 12}}]"),
          "strict_enums rejects unlisted integer enum 12");
    check(sel_strict.accepts_text("[{\"name\": \"setMute\", \"arguments\": {\"muted\": true}}]"),
          "strict_enums accepts boolean enum");

    // Step-by-step forced <tool_call> -> call with shared-prefix integer enum 10 -> EOS
    neudecide::ConstrainedSelector sel_step(tok, specs, 4, 1, specials, /*strict_enums=*/true);
    std::vector<float> logits(tok.vocab_size(), 0.0f);
    check(sel_step.select(logits.data(), logits.size()) == 4, "step 0 forces <tool_call>");
    auto call_ids = tok.encode("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\", \"days\": 10}}]");
    for (int64_t tid : call_ids) {
        std::fill(logits.begin(), logits.end(), 0.0f);
        logits[1] = 9.0f; // EOS disallowed mid-sequence
        logits[static_cast<size_t>(tid)] = 5.0f;
        check(sel_step.select(logits.data(), logits.size()) == tid, "follows valid grammar token (including 1 -> 10)");
    }
    std::fill(logits.begin(), logits.end(), 0.0f);
    check(sel_step.select(logits.data(), logits.size()) == 1, "emits EOS once complete");
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path examples_dir = argc > 1 ? argv[1] : "examples";
    test_audio(examples_dir);
    test_tokenizer_and_json_dumps();
    test_parse_and_complete_calls();
    test_constrained_selector();

    if (g_failures > 0) {
        std::cerr << g_failures << " unit test(s) FAILED\n";
        return 1;
    }
    std::cout << "All neudecide-cpp unit tests PASSED!\n";
    return 0;
}
