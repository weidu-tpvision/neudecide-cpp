#include "audio.hpp"
#include "neudecide.hpp"
#include "nlohmann/json.hpp"
#include "selector.hpp"
#include "tokenizer.hpp"

#include <cmath>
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
        {"a", -1.0f},
        {"b", -1.0f},
        {"c", -1.0f},
        {"d", -1.0f},
        {"e", -1.0f},
        {"g", -1.0f},
        {"h", -1.0f},
        {"i", -1.0f},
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

    // 2. Resample length 44100 -> 16000
    std::vector<float> sig(44100, 0.25f);
    auto rs = neudecide::resample_sinc(sig.data(), sig.size(), 44100, 16000);
    check(rs.size() == 16000, "resample 44100 -> 16000 produces 16000 samples");
    check(std::abs(rs[8000] - 0.25f) < 1e-3f, "DC level preserved after resampling");

    // 3. PCM16 scaling
    int16_t pcm[3] = {0, 16384, -32768};
    auto f = neudecide::pcm16_to_mono_f32(pcm, 3, 1);
    check(std::abs(f[0] - 0.0f) < 1e-6f && std::abs(f[1] - 0.5f) < 1e-6f && std::abs(f[2] - (-1.0f)) < 1e-6f,
          "pcm16_to_mono_f32 scaling");
}

void test_tokenizer_and_json_dumps() {
    auto tok = neudecide::BpeTokenizer::from_json(make_toy_tokenizer_spec());

    // Roundtrip ASCII + UTF-8 byte fallback
    for (const char* raw : {"name arguments", "caf\xC3\xA9 \xF0\x9F\x8C\xB5", "[]"}) {
        std::string s(raw);
        auto ids = tok.encode(s);
        check(!ids.empty(), "encode non-empty for: " + s);
        check(tok.decode(ids) == s, "roundtrip decode mismatch for: " + s);
    }

    // Python json.dumps formatting parity
    nlohmann::json obj = {{"a", 1}, {"b", "caf\xC3\xA9"}};
    std::string dumped = neudecide::json_dumps_py(obj);
    check(dumped == "{\"a\": 1, \"b\": \"caf\\u00e9\"}",
          "json_dumps_py formatting mismatch: " + dumped);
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
    nlohmann::json tools = nlohmann::json::parse(R"([
        {
            "name": "getWeather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Paris", "London"]},
                    "days": {"type": "integer"}
                },
                "required": ["city"]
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
    check(sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"days\": 3, \"city\": \"Paris\"}}]"),
          "accepts getWeather any key order");
    check(sel.accepts_text("[{\"name\":\"getWeather\",\"arguments\":{\"city\":\"Berlin\",\"days\":-1.5e3}}]"),
          "accepts free-form value when strict_enums=false");

    check(!sel.accepts_text("[{\"name\": \"getNews\", \"arguments\": {}}]"), "rejects unknown tool");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"units\": 1}}]"), "rejects unknown key");
    check(!sel.accepts_text("[{\"name\": \"getTime\", \"arguments\": {\"x\": 1}}]"), "rejects args on 0-arg tool");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"a\", \"city\": \"b\", \"city\": \"c\"}}]"),
          "rejects > maxProperties");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": Paris}}]"), "rejects unquoted string");
    check(!sel.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\"}}"), "rejects incomplete");

    // Strict enum mode
    neudecide::ConstrainedSelector sel_strict(tok, specs, 4, 1, specials, /*strict_enums=*/true);
    check(sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Paris\"}}]"),
          "strict_enums accepts listed enum");
    check(!sel_strict.accepts_text("[{\"name\": \"getWeather\", \"arguments\": {\"city\": \"Berlin\"}}]"),
          "strict_enums rejects unlisted enum");

    // Step-by-step forced <tool_call> -> [] -> EOS
    std::vector<float> logits(tok.vocab_size(), 0.0f);
    check(sel.select(logits.data(), logits.size()) == 4, "step 0 forces <tool_call>");
    auto empty_ids = tok.encode("[]");
    for (int64_t tid : empty_ids) {
        std::fill(logits.begin(), logits.end(), 0.0f);
        logits[1] = 9.0f; // EOS disallowed mid-sequence
        logits[static_cast<size_t>(tid)] = 5.0f;
        check(sel.select(logits.data(), logits.size()) == tid, "follows valid grammar token");
    }
    std::fill(logits.begin(), logits.end(), 0.0f);
    check(sel.select(logits.data(), logits.size()) == 1, "emits EOS once complete");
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
