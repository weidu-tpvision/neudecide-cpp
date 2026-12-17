#include "selector.hpp"

#include <algorithm>
#include <cctype>
#include <numeric>

namespace neudecide {

std::vector<ToolSpec> extract_tool_specs(const nlohmann::json& tools) {
    std::vector<ToolSpec> specs;
    if (!tools.is_array()) return specs;

    for (const auto& tool : tools) {
        if (!tool.is_object() || !tool.contains("name") || !tool["name"].is_string()) continue;
        ToolSpec spec;
        spec.name = tool["name"].get<std::string>();

        if (tool.contains("parameters") && tool["parameters"].is_object()) {
            const auto& p = tool["parameters"];
            bool is_schema = (p.contains("type") && p["type"].is_string() && p["type"] == "object" &&
                              p.contains("properties") && p["properties"].is_object());
            const auto& props = is_schema ? p["properties"] : p;
            if (props.is_object()) {
                for (auto it = props.begin(); it != props.end(); ++it) {
                    spec.param_keys.push_back(it.key());
                    if (it.value().is_object() && it.value().contains("enum") &&
                        it.value()["enum"].is_array()) {
                        std::vector<std::string> enums;
                        for (const auto& ev : it.value()["enum"]) {
                            enums.push_back(json_dumps_py(ev));
                        }
                        if (!enums.empty()) {
                            spec.param_enums.emplace_back(it.key(), std::move(enums));
                        }
                    }
                }
            }
        }
        specs.push_back(std::move(spec));
    }
    return specs;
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
// Returns:
//   0 = invalid prefix
//   1 = valid incomplete prefix (needs more bytes)
//   2 = valid complete sequence (accepting)
enum class MatchResult { Invalid = 0, Prefix = 1, Complete = 2 };

class ToolCallPrefixParser {
public:
    ToolCallPrefixParser(const std::string& s,
                         const std::vector<ToolSpec>& tools,
                         bool strict_enums)
        : s_(s), tools_(tools), strict_enums_(strict_enums) {}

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
    bool strict_enums_;
    size_t pos_ = 0;

    bool eof() const { return pos_ >= s_.size(); }
    char peek() const { return s_[pos_]; }
    void advance() { ++pos_; }

    void skip_ws() {
        while (!eof()) {
            char c = peek();
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                advance();
            } else {
                break;
            }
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

    // Match a JSON string literal whose unescaped content must be one of `allowed`
    // (or any valid JSON string if `allowed` is empty).
    MatchResult parse_string_from_set(const std::vector<std::string>& allowed_json_strings,
                                      int& matched_idx) {
        matched_idx = -1;
        if (eof()) return MatchResult::Prefix;
        if (peek() != '"') return MatchResult::Invalid;

        size_t start = pos_;
        // Check if current remaining slice is a prefix of (or matches) any allowed JSON string.
        std::string_view rem(s_.data() + start, s_.size() - start);
        bool any_prefix = false;
        for (size_t i = 0; i < allowed_json_strings.size(); ++i) {
            const auto& cand = allowed_json_strings[i];
            if (rem.size() < cand.size()) {
                if (cand.compare(0, rem.size(), rem.data(), rem.size()) == 0) {
                    any_prefix = true;
                }
            } else {
                if (rem.compare(0, cand.size(), cand.data(), cand.size()) == 0) {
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
        std::vector<std::string> tool_names_json;
        tool_names_json.reserve(tools_.size());
        for (const auto& t : tools_) {
            tool_names_json.push_back(json_dumps_py(nlohmann::json(t.name)));
        }
        int tool_idx = -1;
        r = parse_string_from_set(tool_names_json, tool_idx);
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

    MatchResult parse_arguments(const ToolSpec& tool) {
        if (eof()) return MatchResult::Prefix;
        if (peek() != '{') return MatchResult::Invalid;
        advance();

        skip_ws();
        if (eof()) return MatchResult::Prefix;
        if (peek() == '}') {
            advance();
            return MatchResult::Complete;
        }
        if (tool.param_keys.empty()) return MatchResult::Invalid;

        std::vector<std::string> key_lits;
        key_lits.reserve(tool.param_keys.size());
        for (const auto& k : tool.param_keys) {
            key_lits.push_back(json_dumps_py(nlohmann::json(k)));
        }

        size_t prop_count = 0;
        while (true) {
            if (prop_count >= tool.param_keys.size()) return MatchResult::Invalid;
            int key_idx = -1;
            MatchResult r = parse_string_from_set(key_lits, key_idx);
            if (r != MatchResult::Complete) return r;

            skip_ws();
            r = expect_literal(":");
            if (r != MatchResult::Complete) return r;

            skip_ws();
            const std::string& key_name = tool.param_keys[static_cast<size_t>(key_idx)];
            const std::vector<std::string>* enums = nullptr;
            if (strict_enums_) {
                for (const auto& pe : tool.param_enums) {
                    if (pe.first == key_name) {
                        enums = &pe.second;
                        break;
                    }
                }
            }
            if (enums && !enums->empty()) {
                int ev_idx = -1;
                r = parse_string_from_set(*enums, ev_idx);
            } else {
                r = parse_json_value(0);
            }
            if (r != MatchResult::Complete) return r;
            ++prop_count;

            skip_ws();
            if (eof()) return MatchResult::Prefix;
            if (peek() == '}') {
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
    size_t n = tokenizer_.vocab_size();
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
    ToolCallPrefixParser parser(candidate, tools_, strict_enums_);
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
    float argmax_val = -1e30f;
    for (size_t i = 0; i < n; ++i) {
        if (allowed_token_[i] && logits[i] > argmax_val) {
            argmax_val = logits[i];
            argmax_id = i;
        }
    }
    if (allowed_token_[argmax_id]) {
        std::string cand = prefix_ + tokenizer_.piece(argmax_id).bytes;
        bool comp = false;
        if (check_prefix(cand, comp)) {
            prefix_ = std::move(cand);
            return static_cast<int64_t>(argmax_id);
        }
    }

    // Fallback: sort allowed token indices by logit descending and pick the first valid one.
    std::vector<size_t> order;
    order.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (allowed_token_[i] && i != argmax_id) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(),
              [logits](size_t a, size_t b) { return logits[a] > logits[b]; });

    for (size_t id : order) {
        std::string cand = prefix_ + tokenizer_.piece(id).bytes;
        bool comp = false;
        if (check_prefix(cand, comp)) {
            prefix_ = std::move(cand);
            return static_cast<int64_t>(id);
        }
    }

    return eos_id_;
}

} // namespace neudecide
