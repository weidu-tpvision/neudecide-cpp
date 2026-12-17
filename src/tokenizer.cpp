#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace neudecide {

namespace {

constexpr const char* kSpWs = "\xE2\x96\x81"; // U+2581 '▁'

PieceType parse_piece_type(const std::string& s) {
    if (s == "NORMAL") return PieceType::NORMAL;
    if (s == "UNKNOWN") return PieceType::UNKNOWN;
    if (s == "CONTROL") return PieceType::CONTROL;
    if (s == "USER_DEFINED") return PieceType::USER_DEFINED;
    if (s == "BYTE") return PieceType::BYTE;
    if (s == "UNUSED") return PieceType::UNUSED;
    throw std::runtime_error("Unknown SentencePiece piece type: " + s);
}

int parse_hex_byte(const std::string& piece) {
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        unsigned int val = 0;
        if (std::sscanf(piece.c_str() + 3, "%02X", &val) == 1) {
            return static_cast<int>(val);
        }
    }
    return -1;
}

std::string replace_sp_ws(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (i + 3 <= s.size() && s[i] == kSpWs[0] && s[i + 1] == kSpWs[1] && s[i + 2] == kSpWs[2]) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(s[i]);
            ++i;
        }
    }
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

struct BpeNode {
    int prev = -1;
    int next = -1;
    std::string text;
    bool alive = true;
};

struct MergeCandidate {
    float score;
    int left;
    int right;
    size_t left_len;
    size_t right_len;

    bool operator<(const MergeCandidate& o) const {
        if (score != o.score) return score < o.score; // max-heap by score
        return left > o.left;                         // tie-break: leftmost first
    }
};

void escape_json_string_py(const std::string& s, std::string& out) {
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') {
            out += "\\\"";
            ++i;
        } else if (c == '\\') {
            out += "\\\\";
            ++i;
        } else if (c == '\b') {
            out += "\\b";
            ++i;
        } else if (c == '\f') {
            out += "\\f";
            ++i;
        } else if (c == '\n') {
            out += "\\n";
            ++i;
        } else if (c == '\r') {
            out += "\\r";
            ++i;
        } else if (c == '\t') {
            out += "\\t";
            ++i;
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
            ++i;
        } else if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else {
            // Decode UTF-8 codepoint and emit \uXXXX (or surrogate pair for > 0xFFFF)
            uint32_t cp = 0;
            size_t len = utf8_char_len(c);
            if (i + len > s.size()) {
                len = 1;
                cp = c;
            } else if (len == 2) {
                cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            } else if (len == 3) {
                cp = ((c & 0x0Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            } else if (len == 4) {
                cp = ((c & 0x07u) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            }
            if (cp <= 0xFFFFu) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                out += buf;
            } else {
                cp -= 0x10000u;
                uint32_t hi = 0xD800u + (cp >> 10);
                uint32_t lo = 0xDC00u + (cp & 0x3FFu);
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
                out += buf;
            }
            i += len;
        }
    }
    out.push_back('"');
}

template <typename JsonType>
void dump_json_py_impl(const JsonType& j, std::string& out) {
    if (j.is_null()) {
        out += "null";
    } else if (j.is_boolean()) {
        out += j.template get<bool>() ? "true" : "false";
    } else if (j.is_number_integer()) {
        out += std::to_string(j.template get<int64_t>());
    } else if (j.is_number_unsigned()) {
        out += std::to_string(j.template get<uint64_t>());
    } else if (j.is_number_float()) {
        out += j.dump();
    } else if (j.is_string()) {
        escape_json_string_py(j.template get<std::string>(), out);
    } else if (j.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) out += ", ";
            dump_json_py_impl(j[i], out);
        }
        out.push_back(']');
    } else if (j.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            escape_json_string_py(it.key(), out);
            out += ": ";
            dump_json_py_impl(it.value(), out);
        }
        out.push_back('}');
    }
}

} // namespace

std::string json_dumps_py(const nlohmann::ordered_json& j) {
    std::string out;
    dump_json_py_impl(j, out);
    return out;
}

std::string json_dumps_py(const nlohmann::json& j) {
    std::string out;
    dump_json_py_impl(j, out);
    return out;
}

BpeTokenizer BpeTokenizer::from_json_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Cannot open tokenizer file: " + path);
    }
    nlohmann::json spec;
    f >> spec;
    return from_json(spec);
}

BpeTokenizer BpeTokenizer::from_json(const nlohmann::json& spec) {
    if (spec.value("model_type", "") != "bpe") {
        throw std::runtime_error("Unsupported tokenizer model_type: " + spec.value("model_type", ""));
    }
    BpeTokenizer tok;
    tok.unk_id_ = spec.at("unk_id").get<int64_t>();
    tok.byte_fallback_ = spec.value("byte_fallback", false);
    tok.add_dummy_prefix_ = spec.value("add_dummy_prefix", true);
    tok.remove_extra_whitespaces_ = spec.value("remove_extra_whitespaces", true);
    tok.escape_whitespaces_ = spec.value("escape_whitespaces", true);
    for (int i = 0; i < 256; ++i) tok.byte_ids_[i] = -1;

    const auto& pieces = spec.at("pieces");
    tok.pieces_.reserve(pieces.size());
    tok.piece_to_id_.reserve(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        const auto& item = pieces[i];
        Piece p;
        p.text = item.at(0).get<std::string>();
        p.score = item.at(1).get<float>();
        p.type = parse_piece_type(item.at(2).get<std::string>());

        if (p.type == PieceType::BYTE) {
            int b = parse_hex_byte(p.text);
            if (b >= 0 && b < 256) {
                tok.byte_ids_[b] = static_cast<int64_t>(i);
                p.bytes.assign(1, static_cast<char>(b));
            }
        } else {
            p.bytes = replace_sp_ws(p.text);
        }

        if (p.type == PieceType::USER_DEFINED && !p.text.empty()) {
            tok.user_defined_.emplace_back(p.text, static_cast<int64_t>(i));
        }
        tok.piece_to_id_[p.text] = static_cast<int64_t>(i);
        tok.pieces_.push_back(std::move(p));
    }

    // Longest user-defined symbol first
    std::sort(tok.user_defined_.begin(), tok.user_defined_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return tok;
}

void BpeTokenizer::encode_bpe_slice(std::string_view raw_slice,
                                    std::vector<int64_t>& out) const {
    if (raw_slice.empty()) return;

    std::string text;
    text.reserve(raw_slice.size() * 2 + 3);
    if (escape_whitespaces_) {
        for (char c : raw_slice) {
            if (c == ' ') {
                text += kSpWs;
            } else {
                text.push_back(c);
            }
        }
    } else {
        text.append(raw_slice.data(), raw_slice.size());
    }

    // Split into UTF-8 characters
    std::vector<BpeNode> nodes;
    nodes.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t len = utf8_char_len(static_cast<unsigned char>(text[i]));
        if (i + len > text.size()) len = text.size() - i;
        BpeNode n;
        n.prev = static_cast<int>(nodes.size()) - 1;
        n.next = static_cast<int>(nodes.size()) + 1;
        n.text = text.substr(i, len);
        nodes.push_back(std::move(n));
        i += len;
    }
    if (nodes.empty()) return;
    nodes.back().next = -1;

    std::priority_queue<MergeCandidate> pq;
    std::string merged;
    auto try_push = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        merged.clear();
        merged.reserve(nodes[l].text.size() + nodes[r].text.size());
        merged.append(nodes[l].text);
        merged.append(nodes[r].text);
        auto it = piece_to_id_.find(merged);
        if (it != piece_to_id_.end()) {
            const Piece& p = pieces_[static_cast<size_t>(it->second)];
            if (p.type == PieceType::NORMAL || p.type == PieceType::USER_DEFINED) {
                pq.push(MergeCandidate{p.score, l, r, nodes[l].text.size(), nodes[r].text.size()});
            }
        }
    };

    for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) {
        try_push(i, i + 1);
    }

    while (!pq.empty()) {
        MergeCandidate top = pq.top();
        pq.pop();
        if (!nodes[top.left].alive || !nodes[top.right].alive) continue;
        if (nodes[top.left].next != top.right) continue;
        if (nodes[top.left].text.size() != top.left_len ||
            nodes[top.right].text.size() != top.right_len) {
            continue;
        }
        nodes[top.left].text += nodes[top.right].text;
        nodes[top.right].alive = false;
        int nr = nodes[top.right].next;
        nodes[top.left].next = nr;
        if (nr >= 0) nodes[nr].prev = top.left;

        try_push(nodes[top.left].prev, top.left);
        try_push(top.left, nodes[top.left].next);
    }

    for (int idx = 0; idx >= 0; idx = nodes[idx].next) {
        if (!nodes[idx].alive) continue;
        auto it = piece_to_id_.find(nodes[idx].text);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        } else if (byte_fallback_) {
            for (unsigned char b : nodes[idx].text) {
                int64_t bid = byte_ids_[b];
                out.push_back(bid >= 0 ? bid : unk_id_);
            }
        } else {
            out.push_back(unk_id_);
        }
    }
}

std::vector<int64_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int64_t> out;
    if (text.empty()) return out;

    // 1. Normalize whitespace across the whole string first (matching SentencePiece normalizer order)
    std::string norm;
    norm.reserve(text.size() + 2);
    if (remove_extra_whitespaces_) {
        size_t i = 0;
        size_t end = text.size();
        while (i < end && is_ascii_space(text[i])) ++i;
        while (end > i && is_ascii_space(text[end - 1])) --end;
        if (i >= end) return out;
        if (add_dummy_prefix_) {
            norm.push_back(' ');
        }
        bool prev_sp = false;
        for (; i < end; ++i) {
            if (is_ascii_space(text[i])) {
                if (!prev_sp) {
                    norm.push_back(' ');
                    prev_sp = true;
                }
            } else {
                norm.push_back(text[i]);
                prev_sp = false;
            }
        }
    } else {
        if (add_dummy_prefix_) {
            norm.push_back(' ');
        }
        norm += text;
    }

    if (norm.empty()) return out;

    // 2. Split around user-defined symbols (e.g., <tools>, <tool_call>) while preserving adjacent spaces
    std::string_view sv(norm);
    size_t pos = 0;
    while (pos < sv.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_len = 0;
        int64_t best_id = -1;
        for (const auto& ud : user_defined_) {
            size_t found = sv.find(ud.first, pos);
            if (found != std::string_view::npos &&
                (found < best_pos || (found == best_pos && ud.first.size() > best_len))) {
                best_pos = found;
                best_len = ud.first.size();
                best_id = ud.second;
            }
        }
        if (best_pos == std::string_view::npos) {
            encode_bpe_slice(sv.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_bpe_slice(sv.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string BpeTokenizer::decode(const std::vector<int64_t>& ids) const {
    std::string out;
    for (int64_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) continue;
        const Piece& p = pieces_[static_cast<size_t>(id)];
        if (p.type == PieceType::CONTROL || p.type == PieceType::UNUSED) continue;
        out += p.bytes;
    }
    if (add_dummy_prefix_ && !out.empty() && out[0] == ' ') {
        out.erase(0, 1);
    }
    return out;
}

} // namespace neudecide
