#include "neudecide.hpp"

#include "audio.hpp"
#include "nlohmann/json.hpp"
#include "ort_runtime.hpp"
#include "selector.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace fs = std::filesystem;

namespace neudecide {

namespace {

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string read_text_file(const fs::path& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("Cannot open file: " + p.string());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int resolve_encoder_threads(const Config& c) {
    if (c.threads > 0) return c.threads;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    return std::min(hw, 4);
}

int resolve_decoder_threads(const Config& c) {
    if (c.decoder_threads > 0) return c.decoder_threads;
    const int enc_t = resolve_encoder_threads(c);
    // Single-token M=1 GEMVs suffer futex wake-up overhead when allow_spinning is disabled;
    // default to 1 thread unless spinning is enabled (where 2 threads gives peak throughput).
    return c.allow_spinning ? std::min(enc_t, 2) : 1;
}

struct PreparedTools {
    std::string raw_json;
    std::vector<int64_t> ids;
    std::vector<ToolSpec> specs;
};

} // namespace

struct NeuDecideEngine::Impl {
    Config cfg;
    nlohmann::json model_cfg;
    BpeTokenizer tokenizer;

    int sample_rate = 16000;
    double max_audio_seconds = 30.0;
    size_t max_tools_len = 1536;
    int max_answer_len = 128;
    int64_t num_decoder_layers = 8;
    int64_t num_kv_heads = 4;
    int64_t head_dim = 64;

    int64_t pad_id = 0;
    int64_t eos_id = 1;
    int64_t bos_id = 2;
    int64_t tool_call_id = 4;
    int64_t tools_id = 5;
    std::unordered_set<int64_t> special_ids;

    OrtSessionWrapper audio_encoder;
    OrtSessionWrapper tool_encoder;
    OrtSessionWrapper decoder_step;

    // Thread-safe 4-entry LRU cache of tokenized tool schemas across utterances / UI contexts
    static constexpr size_t kMaxToolsCache = 4;
    std::mutex tools_mu;
    std::vector<std::shared_ptr<const PreparedTools>> tools_cache;

    static const nlohmann::json& resolve_graphs(const nlohmann::json& cfg_json, const std::string& variant) {
        if (cfg_json.contains("variants") && cfg_json["variants"].is_object()) {
            const auto& variants = cfg_json["variants"];
            if (!variants.contains(variant)) {
                throw std::runtime_error("Model has no variant '" + variant + "'");
            }
            return variants.at(variant).at("graphs");
        }
        return cfg_json.at("graphs");
    }

    Impl(const fs::path& model_dir, const Config& c)
        : cfg(c),
          model_cfg(nlohmann::json::parse(read_text_file(model_dir / "config.json"))),
          tokenizer(BpeTokenizer::from_json_file((model_dir / "tokenizer.json").string())),
          audio_encoder(
              (model_dir / resolve_graphs(model_cfg, c.variant).at("audio_encoder").get<std::string>()).string(),
              resolve_encoder_threads(c),
              c.allow_spinning),
          tool_encoder(
              (model_dir / resolve_graphs(model_cfg, c.variant).at("tool_encoder").get<std::string>()).string(),
              resolve_encoder_threads(c),
              c.allow_spinning),
          decoder_step(
              (model_dir / resolve_graphs(model_cfg, c.variant).at("decoder_step").get<std::string>()).string(),
              resolve_decoder_threads(c),
              c.allow_spinning) {
        if (audio_encoder.output_names().size() < 2) {
            throw std::runtime_error("audio_encoder ONNX graph must have at least 2 outputs");
        }
        if (tool_encoder.output_names().size() < 3) {
            throw std::runtime_error("tool_encoder ONNX graph must have at least 3 outputs");
        }
        if (decoder_step.output_names().size() < 3) {
            throw std::runtime_error("decoder_step ONNX graph must have at least 3 outputs");
        }

        sample_rate = model_cfg.value("sample_rate", 16000);
        max_audio_seconds = model_cfg.value("max_audio_seconds", 30.0);
        max_tools_len = model_cfg.value("max_tools_len", 1536u);
        max_answer_len = model_cfg.value("max_answer_len", 128);
        num_decoder_layers = model_cfg.value("num_decoder_layers", 8);
        num_kv_heads = model_cfg.value("num_kv_heads", 4);
        head_dim = model_cfg.value("head_dim", 64);

        const auto& sp = model_cfg.at("special_tokens");
        pad_id = sp.at("pad").get<int64_t>();
        eos_id = sp.at("eos").get<int64_t>();
        bos_id = sp.at("bos").get<int64_t>();
        tool_call_id = sp.at("tool_call").get<int64_t>();
        tools_id = sp.at("tools").get<int64_t>();
        for (auto it = sp.begin(); it != sp.end(); ++it) {
            special_ids.insert(it.value().get<int64_t>());
        }
    }

    std::shared_ptr<const PreparedTools> prepare_tools(const std::string& tools_json) {
        {
            std::lock_guard<std::mutex> lock(tools_mu);
            for (auto it = tools_cache.begin(); it != tools_cache.end(); ++it) {
                if ((*it)->raw_json == tools_json) {
                    auto hit = *it;
                    if (it != tools_cache.begin()) {
                        tools_cache.erase(it);
                        tools_cache.insert(tools_cache.begin(), hit);
                    }
                    return hit;
                }
            }
        }

        // Preserve input object key order identically to Python's json.loads + json.dumps.
        nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(tools_json);
        std::string canonical = json_dumps_py(parsed);

        auto prepared = std::make_shared<PreparedTools>();
        prepared->raw_json = tools_json;
        prepared->ids.push_back(tools_id);
        auto tok_ids = tokenizer.encode(canonical);
        prepared->ids.insert(prepared->ids.end(), tok_ids.begin(), tok_ids.end());
        if (prepared->ids.size() > max_tools_len) {
            std::cerr << "[neudecide] warning: tool list is " << prepared->ids.size()
                      << " tokens; truncated to " << max_tools_len << "\n";
            prepared->ids.resize(max_tools_len);
        }
        prepared->specs = extract_tool_specs(parsed);

        {
            std::lock_guard<std::mutex> lock(tools_mu);
            for (const auto& entry : tools_cache) {
                if (entry->raw_json == tools_json) {
                    return entry;
                }
            }
            if (tools_cache.size() >= kMaxToolsCache) {
                tools_cache.pop_back();
            }
            tools_cache.insert(tools_cache.begin(), prepared);
        }
        return prepared;
    }

    std::string decode_ids(const std::vector<int64_t>& ids) const {
        std::vector<int64_t> filtered;
        filtered.reserve(ids.size());
        size_t start = (!ids.empty() && ids[0] == tool_call_id) ? 1 : 0;
        for (size_t i = start; i < ids.size(); ++i) {
            int64_t id = ids[i];
            if (id == pad_id || id == eos_id || id == bos_id ||
                id == tool_call_id || id == tools_id) {
                continue;
            }
            filtered.push_back(id);
        }
        return tokenizer.decode(filtered);
    }
};

NeuDecideEngine::NeuDecideEngine(const std::string& model_dir, const Config& cfg)
    : impl_(std::make_unique<Impl>(fs::path(model_dir), cfg)) {}

NeuDecideEngine::~NeuDecideEngine() = default;

int NeuDecideEngine::sample_rate() const {
    return impl_->sample_rate;
}

std::string NeuDecideEngine::decode_ids(const std::vector<int64_t>& ids) const {
    return impl_->decode_ids(ids);
}

std::vector<int64_t> NeuDecideEngine::generate_ids_from_f32(const float* mono_samples,
                                                            size_t num_samples,
                                                            int sample_rate,
                                                            const std::string& tools_json,
                                                            Timings* timings) {
    if (sample_rate <= 0) {
        throw std::invalid_argument("sample_rate must be > 0");
    }
    if (num_samples > 0 && !mono_samples) {
        throw std::invalid_argument("mono_samples pointer is null");
    }

    auto t_total = Clock::now();
    auto t0 = t_total;

    const size_t max_target_samples = static_cast<size_t>(impl_->max_audio_seconds * impl_->sample_rate);
    std::vector<float> resampled_buf;
    float empty_wf = 0.0f;
    const float* wf_ptr = &empty_wf;
    size_t wf_size = 0;

    if (sample_rate == impl_->sample_rate) {
        // Zero-copy fast path when input audio is already at 16 kHz.
        wf_size = std::min(num_samples, max_target_samples);
        if (wf_size > 0) {
            wf_ptr = mono_samples;
        }
    } else {
        // Clamp input duration before resampling (keeping +64 samples for filter tap margin).
        const size_t max_in_samples =
            static_cast<size_t>(std::ceil(impl_->max_audio_seconds * static_cast<double>(sample_rate))) + 64;
        const size_t clamped_in = std::min(num_samples, max_in_samples);
        resampled_buf = resample_sinc(mono_samples, clamped_in, sample_rate, impl_->sample_rate);
        if (resampled_buf.size() > max_target_samples) {
            resampled_buf.resize(max_target_samples);
        }
        wf_size = resampled_buf.size();
        if (wf_size > 0) {
            wf_ptr = resampled_buf.data();
        }
    }

    auto prepared_tools = impl_->prepare_tools(tools_json);
    double prep_ms = elapsed_ms(t0);

    // 1. audio_encoder
    auto t_ae = Clock::now();
    int64_t wf_len_val = static_cast<int64_t>(wf_size);
    std::array<int64_t, 2> wf_shape = {1, wf_len_val};
    std::array<int64_t, 1> len_shape = {1};

    std::array<Ort::Value, 2> ae_inputs = {
        Ort::Value::CreateTensor<float>(
            impl_->audio_encoder.mem_info(),
            const_cast<float*>(wf_ptr),
            wf_size,
            wf_shape.data(),
            wf_shape.size()),
        Ort::Value::CreateTensor<int64_t>(
            impl_->audio_encoder.mem_info(),
            &wf_len_val,
            1,
            len_shape.data(),
            len_shape.size()),
    };

    const char* ae_in_names[] = {"waveform", "waveform_len"};
    const auto& ae_out_names = impl_->audio_encoder.output_name_ptrs();
    auto ae_outputs = impl_->audio_encoder.session().Run(
        Ort::RunOptions{nullptr}, ae_in_names, ae_inputs.data(), ae_inputs.size(),
        ae_out_names.data(), ae_out_names.size());
    double ae_ms = elapsed_ms(t_ae);

    // 2. tool_encoder (zero-copy handoff of audio_embeds and audio_len)
    auto t_te = Clock::now();
    std::array<int64_t, 2> tools_shape = {1, static_cast<int64_t>(prepared_tools->ids.size())};
    std::array<Ort::Value, 3> te_inputs = {
        std::move(ae_outputs[0]),
        std::move(ae_outputs[1]),
        Ort::Value::CreateTensor<int64_t>(
            impl_->tool_encoder.mem_info(),
            const_cast<int64_t*>(prepared_tools->ids.data()),
            prepared_tools->ids.size(),
            tools_shape.data(),
            tools_shape.size()),
    };

    const char* te_in_names[] = {"audio_embeds", "audio_len", "tools_ids"};
    const auto& te_out_names = impl_->tool_encoder.output_name_ptrs();
    auto te_outputs = impl_->tool_encoder.session().Run(
        Ort::RunOptions{nullptr}, te_in_names, te_inputs.data(), te_inputs.size(),
        te_out_names.data(), te_out_names.size());
    double te_ms = elapsed_ms(t_te);

    // 3. decoder_step autoregressive loop (zero-copy KV cache handoff)
    auto t_dec = Clock::now();
    std::unique_ptr<Selector> selector;
    if (impl_->cfg.constrained) {
        selector = std::make_unique<ConstrainedSelector>(
            impl_->tokenizer,
            prepared_tools->specs,
            impl_->tool_call_id,
            impl_->eos_id,
            impl_->special_ids,
            impl_->cfg.strict_enums);
    } else {
        selector = std::make_unique<GreedySelector>();
    }

    std::array<int64_t, 5> empty_kv_shape = {
        impl_->num_decoder_layers, 1, impl_->num_kv_heads, 0, impl_->head_dim};
    float dummy_kv = 0.0f;
    Ort::Value past_key = Ort::Value::CreateTensor<float>(
        impl_->decoder_step.mem_info(), &dummy_kv, 0, empty_kv_shape.data(), empty_kv_shape.size());
    Ort::Value past_value = Ort::Value::CreateTensor<float>(
        impl_->decoder_step.mem_info(), &dummy_kv, 0, empty_kv_shape.data(), empty_kv_shape.size());

    const char* dec_in_names[] = {
        "input_ids", "past_key", "past_value", "cross_key", "cross_value", "encoder_mask"};
    const auto& dec_out_names = impl_->decoder_step.output_name_ptrs();

    const int limit = impl_->cfg.max_new_tokens > 0 ? impl_->cfg.max_new_tokens : impl_->max_answer_len;
    int64_t token = impl_->eos_id; // decoder starts from EOS
    std::array<int64_t, 2> id_shape = {1, 1};
    std::vector<int64_t> out_ids;
    out_ids.reserve(static_cast<size_t>(limit));

    for (int step = 0; step < limit; ++step) {
        Ort::Value input_ids = Ort::Value::CreateTensor<int64_t>(
            impl_->decoder_step.mem_info(), &token, 1, id_shape.data(), id_shape.size());

        // Borrow cross_key, cross_value, encoder_mask without copying
        const OrtValue* raw_inputs[6] = {
            static_cast<const OrtValue*>(input_ids),
            static_cast<const OrtValue*>(past_key),
            static_cast<const OrtValue*>(past_value),
            static_cast<const OrtValue*>(te_outputs[0]),
            static_cast<const OrtValue*>(te_outputs[1]),
            static_cast<const OrtValue*>(te_outputs[2]),
        };

        std::vector<Ort::Value> dec_outputs(dec_out_names.size());
        Ort::ThrowOnError(Ort::GetApi().Run(
            static_cast<OrtSession*>(impl_->decoder_step.session()),
            nullptr,
            dec_in_names,
            raw_inputs,
            6,
            dec_out_names.data(),
            dec_out_names.size(),
            reinterpret_cast<OrtValue**>(dec_outputs.data())));

        auto logits_info = dec_outputs[0].GetTensorTypeAndShapeInfo();
        size_t vocab_size = logits_info.GetElementCount();
        const float* logits_ptr = dec_outputs[0].GetTensorData<float>();

        token = selector->select(logits_ptr, vocab_size);
        past_key = std::move(dec_outputs[1]);
        past_value = std::move(dec_outputs[2]);

        if (token == impl_->eos_id) {
            break;
        }
        out_ids.push_back(token);
    }

    double dec_ms = elapsed_ms(t_dec);
    double total_ms = elapsed_ms(t_total);

    if (timings) {
        timings->audio_prep_ms = prep_ms;
        timings->audio_enc_ms = ae_ms;
        timings->tool_enc_ms = te_ms;
        timings->decode_ms = dec_ms;
        timings->total_ms = total_ms;
        timings->output_tokens = static_cast<int>(out_ids.size());
    }
    return out_ids;
}

std::vector<ToolCall> NeuDecideEngine::generate_from_f32(const float* mono_samples,
                                                         size_t num_samples,
                                                         int sample_rate,
                                                         const std::string& tools_json,
                                                         Timings* timings) {
    const int limit = impl_->cfg.max_new_tokens > 0 ? impl_->cfg.max_new_tokens : impl_->max_answer_len;
    auto ids = generate_ids_from_f32(mono_samples, num_samples, sample_rate, tools_json, timings);
    std::string text = impl_->decode_ids(ids);
    if (static_cast<int>(ids.size()) < limit) {
        return parse_calls(text);
    }
    auto calls = complete_calls(text);
    std::cerr << "[neudecide] warning: answer reached " << limit
              << "-token limit; returning " << calls.size() << " completed call(s)\n";
    return calls;
}

std::vector<ToolCall> NeuDecideEngine::generate_from_pcm16(const int16_t* samples,
                                                           size_t num_frames,
                                                           int channels,
                                                           int sample_rate,
                                                           const std::string& tools_json,
                                                           Timings* timings) {
    auto mono = pcm16_to_mono_f32(samples, num_frames, channels);
    return generate_from_f32(mono.data(), mono.size(), sample_rate, tools_json, timings);
}

std::vector<ToolCall> NeuDecideEngine::generate_from_wav(const std::string& wav_path,
                                                         const std::string& tools_json,
                                                         Timings* timings) {
    auto buf = load_wav(wav_path);
    return generate_from_f32(buf.samples.data(), buf.samples.size(), buf.sample_rate, tools_json, timings);
}

std::vector<ToolCall> parse_calls(const std::string& text) {
    std::vector<ToolCall> out;
    try {
        nlohmann::json j = nlohmann::json::parse(text);
        if (!j.is_array()) return out;
        for (const auto& item : j) {
            if (!item.is_object() || !item.contains("name") || !item["name"].is_string()) {
                return {};
            }
            ToolCall c;
            c.name = item["name"].get<std::string>();
            if (item.contains("arguments")) {
                c.arguments_json = item["arguments"].dump();
            } else {
                c.arguments_json = "{}";
            }
            out.push_back(std::move(c));
        }
    } catch (...) {
        return {};
    }
    return out;
}

std::vector<ToolCall> complete_calls(const std::string& text) {
    std::vector<ToolCall> calls;
    size_t i = 0;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) {
        ++i;
    }
    if (i >= text.size() || text[i] != '[') return calls;
    ++i;

    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' ||
                                   text[i] == '\n' || text[i] == ',')) {
            ++i;
        }
        if (i >= text.size() || text[i] != '{') break;

        // Scan matching balanced JSON object respecting strings/escapes
        size_t start = i;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        size_t end = std::string::npos;
        for (size_t j = start; j < text.size(); ++j) {
            char c = text[j];
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') {
                    in_str = true;
                } else if (c == '{') {
                    ++depth;
                } else if (c == '}') {
                    --depth;
                    if (depth == 0) {
                        end = j + 1;
                        break;
                    }
                }
            }
        }
        if (end == std::string::npos) break;

        try {
            nlohmann::json obj = nlohmann::json::parse(text.substr(start, end - start));
            if (!obj.is_object() || !obj.contains("name") || !obj["name"].is_string()) break;
            ToolCall c;
            c.name = obj["name"].get<std::string>();
            c.arguments_json = obj.contains("arguments") ? obj["arguments"].dump() : "{}";
            calls.push_back(std::move(c));
        } catch (...) {
            break;
        }
        i = end;
    }
    return calls;
}

} // namespace neudecide
