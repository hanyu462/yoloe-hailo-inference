#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace yoloe {

// The tokenizer of CLIP (byte pair encoding, lower case), which the MobileCLIP
// text encoder takes its input from. Same result as `clip.tokenize(text,
// truncate=True)` for ASCII text; other characters are dropped.
class ClipTokenizer {
public:
    static constexpr int kContextLength = 77;
    static constexpr std::int32_t kStartOfText = 49406, kEndOfText = 49407;

    // `merges_path`: the 48894 merge rules of CLIP's vocabulary, one "left right" per line.
    bool load(const std::string& merges_path);

    // start token, the tokens of `text`, end token, then zeros: kContextLength ids.
    std::vector<std::int32_t> encode(const std::string& text) const;

private:
    void append_word(const std::string& word, std::vector<std::int32_t>* ids) const;

    std::unordered_map<std::string, std::int32_t> ids_;    // token -> id
    std::unordered_map<std::string, int>          ranks_;  // "left right" -> order of the merge rule
};

} // namespace yoloe
