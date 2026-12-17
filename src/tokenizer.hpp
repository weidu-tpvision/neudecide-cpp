#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"

namespace neudecide {

enum class PieceType : uint8_t {
    NORMAL = 1,
    UNKNOWN = 2,
    CONTROL = 3,
    USER_DEFINED = 4,
    UNUSED = 5,
    BYTE = 6,
};

struct Piece {
    std::string text;
    float score = 0.0f;
    PieceType type = PieceType::NORMAL;
    std::string bytes;  // decoded output bytes (▁ -> ' ', <0xNN> -> raw byte)
};

/// Pure C++17 SentencePiece BPE tokenizer loaded from tokenizer.json (no protobuf/libsentencepiece).
class BpeTokenizer {
public:
    static BpeTokenizer from_json_file(const std::string& path);
    static BpeTokenizer from_json(const nlohmann::json& spec);

    std::vector<int64_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int64_t>& ids) const;

    size_t vocab_size() const { return pieces_.size(); }
    const Piece& piece(size_t id) const { return pieces_[id]; }
    const std::vector<Piece>& pieces() const { return pieces_; }

private:
    void encode_bpe_slice(std::string_view raw_slice, std::vector<int64_t>& out) const;

    std::vector<Piece> pieces_;
    std::unordered_map<std::string, int64_t> piece_to_id_;
    std::vector<std::pair<std::string, int64_t>> user_defined_; // sorted longest-first
    int64_t byte_ids_[256];

    int64_t unk_id_ = 3;
    bool byte_fallback_ = true;
    bool add_dummy_prefix_ = true;
    bool remove_extra_whitespaces_ = true;
    bool escape_whitespaces_ = true;
};

/// Serialize JSON identically to Python's json.dumps(obj) defaults:
/// separators=(", ", ": "), ensure_ascii=True (\uXXXX escapes for non-ASCII).
/// Use ordered_json to preserve input object key insertion order (matching Python dict).
std::string json_dumps_py(const nlohmann::ordered_json& j);
std::string json_dumps_py(const nlohmann::json& j);

} // namespace neudecide
