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
    std::vector<std::string> param_keys;
    // Optional enum values (raw JSON literals, e.g. "\"bathroom\"") per param key
    std::vector<std::pair<std::string, std::vector<std::string>>> param_enums;
};

/// Extract tool specs from JSON array (supports both JSON Schema and flat parameter maps).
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
/// where CALL := {"name": "<tool>", "arguments": {<allowed_key>: <json_value>, ...}}
/// Optionally enforces JSON Schema enum values when strict_enums is true.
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
    int64_t tool_call_id_;
    int64_t eos_id_;
    std::vector<uint8_t> allowed_token_;
    bool strict_enums_ = false;
    bool started_ = false;

    // Incremental parser state
    struct State;
    std::string prefix_;

    bool check_prefix(const std::string& candidate, bool& complete) const;
};

} // namespace neudecide
