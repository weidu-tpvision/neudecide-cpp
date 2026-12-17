#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "nlohmann/json.hpp"
#include "tokenizer.hpp"

namespace neudecide {

struct ToolSpec {
    std::string name;
    std::string name_json;                       // precomputed JSON string literal (e.g. "\"cleanRoom\"")
    std::vector<std::string> param_keys;
    std::vector<std::string> param_keys_json;    // precomputed JSON string literals per key
    uint64_t required_mask = 0;                  // bit i set if param_keys[i] is required (for i < 64)
    std::vector<uint8_t> required_flags;         // 1 if param_keys[i] is required (supports >64 params)
    // Optional enum values (raw JSON literals, e.g. "\"bathroom\"", "10", "true") indexed by key_idx
    std::vector<std::vector<std::string>> param_enums_by_key;
};

/// Extract tool specs from JSON array (supports both JSON Schema and flat parameter maps).
std::vector<ToolSpec> extract_tool_specs(const nlohmann::ordered_json& tools);
std::vector<ToolSpec> extract_tool_specs(const nlohmann::json& tools);

class Selector {
public:
    virtual ~Selector() = default;
    virtual int64_t select(const float* logits, size_t vocab_size) = 0;
};

class GreedySelector final : public Selector {
public:
    int64_t select(const float* logits, size_t vocab_size) override;
};

/// Native C++17 incremental JSON Tool-Call FSM constrained decoder.
/// Enforces: WS? [ ] | WS? [ CALL (, CALL)* ]
/// where CALL := {"name": "<tool>", "arguments": {<unique_allowed_key>: <json_value>, ...}}
/// Enforces unique parameter keys, JSON Schema "required" keys, and (when strict_enums is true)
/// JSON Schema enum values of any JSON type (string, number, integer, boolean, null).
class ConstrainedSelector final : public Selector {
public:
    ConstrainedSelector(const BpeTokenizer& tokenizer,
                        const std::vector<ToolSpec>& tools,
                        int64_t tool_call_id,
                        int64_t eos_id,
                        const std::unordered_set<int64_t>& special_ids,
                        bool strict_enums = false);

    int64_t select(const float* logits, size_t vocab_size) override;

    /// Helper for unit testing: returns true if `text` is a complete, accepted tool-call list.
    bool accepts_text(const std::string& text) const;

private:
    const BpeTokenizer& tokenizer_;
    std::vector<ToolSpec> tools_;
    std::vector<std::string> tool_names_json_;
    int64_t tool_call_id_;
    int64_t eos_id_;
    std::vector<uint8_t> allowed_token_;
    bool strict_enums_ = false;
    bool started_ = false;

    std::string prefix_;
    std::string cand_buf_;
    std::vector<size_t> order_buf_;

    bool check_prefix(const std::string& candidate, bool& complete) const;
};

} // namespace neudecide
