#include "selector.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <numeric>
#include <string_view>

namespace neudecide {

namespace {

template <typename JsonType>
std::vector<ToolSpec> extract_tool_specs_impl(const JsonType& tools) {
    std::vector<ToolSpec> specs;
    if (!tools.is_array()) return specs;

    for (const auto& tool : tools) {
        if (!tool.is_object() || !tool.contains("name") || !tool["name"].is_string()) continue;
        ToolSpec spec;
        spec.name = tool["name"].template get<std::string>();
        spec.name_json = json_dumps_py(nlohmann::json(spec.name));

        if (tool.contains("parameters") && tool["parameters"].is_object()) {
            const auto& p = tool["parameters"];
            const bool is_schema = (p.contains("type") && p["type"].is_string() && p["type"] == "object" &&
                                    p.contains("properties") && p["properties"].is_object());
            const auto& props = is_schema ? p["properties"] : p;
            if (props.is_object()) {
                for (auto it = props.begin(); it != props.end(); ++it) {
                    spec.param_keys.push_back(it.key());
                    spec.param_keys_json.push_back(json_dumps_py(nlohmann::json(it.key())));

                    std::vector<std::string> enums;
                    if (it.value().is_object() && it.value().contains("enum") &&
                        it.value()["enum"].is_array()) {
                        for (const auto& ev : it.value()["enum"]) {
                            std::string utf8_lit = ev.dump();
                            enums.push_back(utf8_lit);
                            std::string ascii_lit = json_dumps_py(nlohmann::json::parse(utf8_lit));
                            if (ascii_lit != utf8_lit) {
                                enums.push_back(std::move(ascii_lit));
                            }
                        }
                    }
                    spec.param_enums_by_key.push_back(std::move(enums));
                }
            }

            spec.required_flags.assign(spec.param_keys.size(), 0);
            if (is_schema && p.contains("required") && p["required"].is_array()) {
                for (const auto& req : p["required"]) {
                    if (!req.is_string()) continue;
                    const std::string req_name = req.template get<std::string>();
                    for (size_t k = 0; k < spec.param_keys.size(); ++k) {
                        if (spec.param_keys[k] == req_name) {
                            spec.required_flags[k] = 1;
                            if (k < 64) {
                                spec.required_mask |= (uint64_t{1} << k);
                            }
                            break;
                        }
                    }
                }
            }
        }
        specs.push_back(std::move(spec));
    }
    return specs;
}

} // namespace

std::vector<ToolSpec> extract_tool_specs(const nlohmann::ordered_json& tools) {
    return extract_tool_specs_impl(tools);
}

std::vector<ToolSpec> extract_tool_specs(const nlohmann::json& tools) {
    return extract_tool_specs_impl(tools);
}

int64_t GreedySelector::select(const float* logits, size_t vocab_size) {
    if (vocab_size == 0) return 0;
    size_t best = 0;
    float best_val = logits[0];
    for (size_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = i;
        }
    }
    return static_cast<int64_t>(best);
}

namespace {

// Recursive-descent prefix recognizer for NeuDecide's tool-call JSON grammar.
enum class MatchResult { Invalid = 0, Prefix = 1, Complete = 2 };

class ToolCallPrefixParser {
public:
    ToolCallPrefixParser(const std::string& s,
                         const std::vector<ToolSpec>& tools,
                         const std::vector<std::string>& tool_names_json,
                         bool strict_enums)
        : s_(s),
          tools_(tools),
          tool_names_json_(tool_names_json),
          strict_enums_(strict_enums) {}

    MatchResult parse() {
        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() != '[') return MatchResult::Invalid;
        advance();

        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() == ']') {
            advance();
            return eof() ? MatchResult::Complete : MatchResult::Invalid;
        }
        if (tools_.empty()) return MatchResult::Invalid;

        while (true) {
            MatchResult r = parse_call();
            if (r != MatchResult::Complete) return r;

            skip_ws();
            if (eof()) return MatchResult::Prefix;
            if (peek() == ']') {
                advance();
                return eof() ? MatchResult::Complete : MatchResult::Invalid;
            }
            if (peek() != ',') return MatchResult::Invalid;
            advance();
            skip_ws();
            if (eof()) return MatchResult::Prefix;
        }
    }

private:
    const std::string& s_;
    const std::vector<ToolSpec>& tools_;
    const std::vector<std::string>& tool_names_json_;
    bool strict_enums_;
    size_t pos_ = 0;

    bool eof() const { return pos_ >= s_.size(); }
    char peek() const { return s_[pos_]; }
    void advance() { ++pos_; }

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static bool is_arg_delim(char c) {
        return is_ws(c) || c == ',' || c == '}';
    }

    void skip_ws() {
        while (!eof() && is_ws(peek())) {
            advance();
        }
    }

    MatchResult expect_literal(const char* lit) {
        for (size_t i = 0; lit[i] != '\0'; ++i) {
            if (eof()) return MatchResult::Prefix;
            if (peek() != lit[i]) return MatchResult::Invalid;
            advance();
        }
        return MatchResult::Complete;
    }

    // Match a JSON literal from `allowed_literals`.
    // When `require_arg_delim` is true (for enum values that may be numbers/booleans/strings),
    // non-EOF completion requires the following byte to be whitespace, ',' or '}' so prefixes
    // like `1` do not prematurely match `10` or `1.5`.
    MatchResult parse_literal_from_set(const std::vector<std::string>& allowed_literals,
                                       int& matched_idx,
                                       bool require_arg_delim) {
        matched_idx = -1;
        if (eof()) return MatchResult::Prefix;

        const size_t start = pos_;
        const std::string_view rem(s_.data() + start, s_.size() - start);
        bool any_prefix = false;
        for (size_t i = 0; i < allowed_literals.size(); ++i) {
            const auto& cand = allowed_literals[i];
            if (rem.size() < cand.size()) {
                if (cand.compare(0, rem.size(), rem.data(), rem.size()) == 0) {
                    any_prefix = true;
                }
            } else if (rem.compare(0, cand.size(), cand.data(), cand.size()) == 0) {
                if (!require_arg_delim || rem.size() == cand.size() || is_arg_delim(rem[cand.size()])) {
                    pos_ = start + cand.size();
                    matched_idx = static_cast<int>(i);
                    return MatchResult::Complete;
                }
            }
        }
        return any_prefix ? MatchResult::Prefix : MatchResult::Invalid;
    }

    MatchResult parse_call() {
        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() != '{') return MatchResult::Invalid;
        advance();

        // "name"
        skip_ws();
        MatchResult r = expect_literal("\"name\"");
        if (r != MatchResult::Complete) return r;

        skip_ws();
        r = expect_literal(":");
        if (r != MatchResult::Complete) return r;

        skip_ws();
        int tool_idx = -1;
        r = parse_literal_from_set(tool_names_json_, tool_idx, /*require_arg_delim=*/false);
        if (r != MatchResult::Complete) return r;

        skip_ws();
        r = expect_literal(",");
        if (r != MatchResult::Complete) return r;

        // "arguments"
        skip_ws();
        r = expect_literal("\"arguments\"");
        if (r != MatchResult::Complete) return r;

        skip_ws();
        r = expect_literal(":");
        if (r != MatchResult::Complete) return r;

        skip_ws();
        r = parse_arguments(tools_[static_cast<size_t>(tool_idx)]);
        if (r != MatchResult::Complete) return r;

        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() != '}') return MatchResult::Invalid;
        advance();
        return MatchResult::Complete;
    }

    static bool has_all_required(const ToolSpec& tool,
                                 uint64_t seen_mask,
                                 const std::vector<uint8_t>& seen_ext) {
        if ((seen_mask & tool.required_mask) != tool.required_mask) {
            return false;
        }
        for (size_t k = 64; k < tool.required_flags.size(); ++k) {
            if (tool.required_flags[k] && (k >= seen_ext.size() || !seen_ext[k])) {
                return false;
            }
        }
        return true;
    }

    MatchResult parse_arguments(const ToolSpec& tool) {
        if (eof()) return MatchResult::Prefix;
        if (peek() != '{') return MatchResult::Invalid;
        advance();

        uint64_t seen_mask = 0;
        std::vector<uint8_t> seen_ext;
        if (tool.param_keys.size() > 64) {
            seen_ext.assign(tool.param_keys.size(), 0);
        }

        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() == '}') {
            if (!has_all_required(tool, seen_mask, seen_ext)) {
                return MatchResult::Invalid;
            }
            advance();
            return MatchResult::Complete;
        }
        if (tool.param_keys.empty()) return MatchResult::Invalid;

        size_t prop_count = 0;
        while (true) {
            if (prop_count >= tool.param_keys.size()) return MatchResult::Invalid;
            int key_idx = -1;
            MatchResult r = parse_literal_from_set(tool.param_keys_json, key_idx, /*require_arg_delim=*/false);
            if (r != MatchResult::Complete) return r;

            const size_t k = static_cast<size_t>(key_idx);
            if (k < 64) {
                const uint64_t bit = (uint64_t{1} << k);
                if ((seen_mask & bit) != 0) return MatchResult::Invalid; // reject duplicate key
                seen_mask |= bit;
            } else {
                if (seen_ext[k]) return MatchResult::Invalid;
                seen_ext[k] = 1;
            }

            skip_ws();
            r = expect_literal(":");
            if (r != MatchResult::Complete) return r;

            skip_ws();
            const std::vector<std::string>* enums = nullptr;
            if (strict_enums_ && k < tool.param_enums_by_key.size() &&
                !tool.param_enums_by_key[k].empty()) {
                enums = &tool.param_enums_by_key[k];
            }
            if (enums) {
                int ev_idx = -1;
                r = parse_literal_from_set(*enums, ev_idx, /*require_arg_delim=*/true);
            } else {
                r = parse_json_value(0);
            }
            if (r != MatchResult::Complete) return r;
            ++prop_count;

            skip_ws();
            if (eof()) return MatchResult::Prefix;
            if (peek() == '}') {
                if (!has_all_required(tool, seen_mask, seen_ext)) {
                    return MatchResult::Invalid;
                }
                advance();
                return MatchResult::Complete;
            }
            if (peek() != ',') return MatchResult::Invalid;
            advance();
            skip_ws();
            if (eof()) return MatchResult::Prefix;
        }
    }

    static bool is_hex(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    MatchResult parse_json_string() {
        if (eof()) return MatchResult::Prefix;
        if (peek() != '"') return MatchResult::Invalid;
        advance();
        while (!eof()) {
            unsigned char c = static_cast<unsigned char>(peek());
            if (c == '"') {
                advance();
                return MatchResult::Complete;
            }
            if (c < 0x20) return MatchResult::Invalid;
            if (c == '\\') {
                advance();
                if (eof()) return MatchResult::Prefix;
                char esc = peek();
                if (esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
                    esc == 'f' || esc == 'n' || esc == 'r' || esc == 't') {
                    advance();
                } else if (esc == 'u') {
                    advance();
                    for (int k = 0; k < 4; ++k) {
                        if (eof()) return MatchResult::Prefix;
                        if (!is_hex(peek())) return MatchResult::Invalid;
                        advance();
                    }
                } else {
                    return MatchResult::Invalid;
                }
            } else {
                advance();
            }
        }
        return MatchResult::Prefix;
    }

    MatchResult parse_json_number() {
        if (eof()) return MatchResult::Prefix;
        if (peek() == '-') {
            advance();
            if (eof()) return MatchResult::Prefix;
        }
        if (peek() == '0') {
            advance();
        } else if (peek() >= '1' && peek() <= '9') {
            advance();
            while (!eof() && peek() >= '0' && peek() <= '9') advance();
        } else {
            return MatchResult::Invalid;
        }
        if (eof()) return MatchResult::Prefix; // could still add digits, '.', or 'e'
        if (peek() == '.') {
            advance();
            if (eof()) return MatchResult::Prefix;
            if (!(peek() >= '0' && peek() <= '9')) return MatchResult::Invalid;
            while (!eof() && peek() >= '0' && peek() <= '9') advance();
            if (eof()) return MatchResult::Prefix;
        }
        if (peek() == 'e' || peek() == 'E') {
            advance();
            if (eof()) return MatchResult::Prefix;
            if (peek() == '+' || peek() == '-') {
                advance();
                if (eof()) return MatchResult::Prefix;
            }
            if (!(peek() >= '0' && peek() <= '9')) return MatchResult::Invalid;
            while (!eof() && peek() >= '0' && peek() <= '9') advance();
            if (eof()) return MatchResult::Prefix;
        }
        return MatchResult::Complete;
    }

    MatchResult parse_json_value(int depth) {
        if (depth > 16) return MatchResult::Invalid;
        skip_ws();
        if (eof()) return MatchResult::Prefix;
        char c = peek();
        if (c == '"') return parse_json_string();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_json_number();
        if (c == 't') return expect_literal("true");
        if (c == 'f') return expect_literal("false");
        if (c == 'n') return expect_literal("null");
        if (c == '[') {
            advance();
            skip_ws();
            if (eof()) return MatchResult::Prefix;
            if (peek() == ']') {
                advance();
                return MatchResult::Complete;
            }
            while (true) {
                MatchResult r = parse_json_value(depth + 1);
                if (r != MatchResult::Complete) return r;
                skip_ws();
                if (eof()) return MatchResult::Prefix;
                if (peek() == ']') {
                    advance();
                    return MatchResult::Complete;
                }
                if (peek() != ',') return MatchResult::Invalid;
                advance();
            }
        }
        if (c == '{') {
            advance();
            skip_ws();
            if (eof()) return MatchResult::Prefix;
            if (peek() == '}') {
                advance();
                return MatchResult::Complete;
            }
            while (true) {
                skip_ws();
                MatchResult r = parse_json_string();
                if (r != MatchResult::Complete) return r;
                skip_ws();
                r = expect_literal(":");
                if (r != MatchResult::Complete) return r;
                r = parse_json_value(depth + 1);
                if (r != MatchResult::Complete) return r;
                skip_ws();
                if (eof()) return MatchResult::Prefix;
                if (peek() == '}') {
                    advance();
                    return MatchResult::Complete;
                }
                if (peek() != ',') return MatchResult::Invalid;
                advance();
            }
        }
        return MatchResult::Invalid;
    }
};

} // namespace

ConstrainedSelector::ConstrainedSelector(const BpeTokenizer& tokenizer,
                                         const std::vector<ToolSpec>& tools,
                                         int64_t tool_call_id,
                                         int64_t eos_id,
                                         const std::unordered_set<int64_t>& special_ids,
                                         bool strict_enums)
    : tokenizer_(tokenizer),
      tools_(tools),
      tool_call_id_(tool_call_id),
      eos_id_(eos_id),
      strict_enums_(strict_enums) {
    tool_names_json_.reserve(tools_.size());
    for (auto& t : tools_) {
        if (t.name_json.empty()) {
            t.name_json = json_dumps_py(nlohmann::json(t.name));
        }
        if (t.param_keys_json.size() != t.param_keys.size()) {
            t.param_keys_json.clear();
            t.param_keys_json.reserve(t.param_keys.size());
            for (const auto& k : t.param_keys) {
                t.param_keys_json.push_back(json_dumps_py(nlohmann::json(k)));
            }
        }
        tool_names_json_.push_back(t.name_json);
    }

    const size_t n = tokenizer_.vocab_size();
    allowed_token_.assign(n, 1);
    for (size_t i = 0; i < n; ++i) {
        const Piece& p = tokenizer_.piece(i);
        if (p.type == PieceType::CONTROL || p.type == PieceType::UNKNOWN ||
            p.type == PieceType::UNUSED || special_ids.count(static_cast<int64_t>(i)) > 0 ||
            p.bytes.empty()) {
            allowed_token_[i] = 0;
        }
    }
}

bool ConstrainedSelector::check_prefix(const std::string& candidate, bool& complete) const {
    ToolCallPrefixParser parser(candidate, tools_, tool_names_json_, strict_enums_);
    MatchResult r = parser.parse();
    complete = (r == MatchResult::Complete);
    return r != MatchResult::Invalid;
}

bool ConstrainedSelector::accepts_text(const std::string& text) const {
    bool complete = false;
    return check_prefix(text, complete) && complete;
}

int64_t ConstrainedSelector::select(const float* logits, size_t vocab_size) {
    if (!started_) {
        started_ = true;
        return tool_call_id_;
    }

    // If the grammar is already complete, emit EOS immediately.
    bool already_complete = false;
    if (!prefix_.empty() && check_prefix(prefix_, already_complete) && already_complete) {
        return eos_id_;
    }

    const size_t n = std::min(vocab_size, tokenizer_.vocab_size());

    // Fast path: check unconstrained argmax first (succeeds >90% of steps in O(1) FSM checks).
    size_t argmax_id = 0;
    float argmax_val = -std::numeric_limits<float>::infinity();
    bool found_argmax = false;
    for (size_t i = 0; i < n; ++i) {
        if (allowed_token_[i] && (!found_argmax || logits[i] > argmax_val)) {
            argmax_val = logits[i];
            argmax_id = i;
            found_argmax = true;
        }
    }
    if (found_argmax) {
        cand_buf_.assign(prefix_);
        cand_buf_.append(tokenizer_.piece(argmax_id).bytes);
        bool comp = false;
        if (check_prefix(cand_buf_, comp)) {
            prefix_ = cand_buf_;
            return static_cast<int64_t>(argmax_id);
        }
    }

    // Fallback: sort allowed token indices by logit descending and pick the first valid one.
    order_buf_.clear();
    order_buf_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (allowed_token_[i] && (!found_argmax || i != argmax_id)) {
            order_buf_.push_back(i);
        }
    }
    std::sort(order_buf_.begin(), order_buf_.end(),
              [logits](size_t a, size_t b) { return logits[a] > logits[b]; });

    for (size_t id : order_buf_) {
        cand_buf_.assign(prefix_);
        cand_buf_.append(tokenizer_.piece(id).bytes);
        bool comp = false;
        if (check_prefix(cand_buf_, comp)) {
            prefix_ = cand_buf_;
            return static_cast<int64_t>(id);
        }
    }

    return eos_id_;
}

} // namespace neudecide
