#include "text/clip_tokenizer.hpp"

#include <cctype>
#include <fstream>
#include <iostream>
#include <limits>

namespace yoloe {

namespace {

constexpr int  kMergeCount = 48894;
constexpr char kEndOfWord[] = "</w>";
// Vocabulary order: the 256 byte values, the same with the end-of-word mark,
// then one token per merge rule. Printable ASCII comes first among the bytes.
constexpr int kFirstPrintable = 33, kLastPrintable = 126, kByteTokens = 256;

bool is_letter(char c) { return c >= 'a' && c <= 'z'; }
bool is_digit(char c)  { return c >= '0' && c <= '9'; }
bool is_symbol(char c) { return c >= kFirstPrintable && c <= kLastPrintable && !is_letter(c) && !is_digit(c); }

// CLIP splits these off as words of their own: 's 't 're 've 'm 'll 'd
size_t contraction_length(const std::string& text, size_t i) {
    static const char* const kContractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (const char* c : kContractions) {
        const std::string s(c);
        if (text.compare(i, s.size(), s) == 0) return s.size();
    }
    return 0;
}

}  // namespace

bool ClipTokenizer::load(const std::string& merges_path) {
    ids_.clear();
    ranks_.clear();
    for (int c = kFirstPrintable; c <= kLastPrintable; ++c) {
        const std::string symbol(1, static_cast<char>(c));
        ids_[symbol]              = c - kFirstPrintable;
        ids_[symbol + kEndOfWord] = c - kFirstPrintable + kByteTokens;
    }
    std::ifstream file(merges_path);
    int rank = 0;
    for (std::string line; std::getline(file, line); ++rank) {
        const size_t space = line.find(' ');
        if (space == std::string::npos) break;
        ranks_[line] = rank;
        ids_[line.substr(0, space) + line.substr(space + 1)] = 2 * kByteTokens + rank;
    }
    if (rank != kMergeCount) {
        std::cerr << "[ClipTokenizer] " << merges_path << ": read " << rank << " merge rules, expected "
                  << kMergeCount << "\n";
        return false;
    }
    return true;
}

// Byte pair encoding of one word: start from its characters (the last one
// carries the end-of-word mark) and keep applying the earliest merge rule.
void ClipTokenizer::append_word(const std::string& word, std::vector<std::int32_t>* ids) const {
    std::vector<std::string> symbols;
    for (char c : word) symbols.emplace_back(1, c);
    symbols.back() += kEndOfWord;

    while (symbols.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        std::string left, right;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto found = ranks_.find(symbols[i] + " " + symbols[i + 1]);
            if (found != ranks_.end() && found->second < best_rank) {
                best_rank = found->second;
                left  = symbols[i];
                right = symbols[i + 1];
            }
        }
        if (best_rank == std::numeric_limits<int>::max()) break;
        std::vector<std::string> merged;
        for (size_t i = 0; i < symbols.size(); ++i) {
            if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
                merged.push_back(left + right);
                ++i;
            } else {
                merged.push_back(symbols[i]);
            }
        }
        symbols.swap(merged);
    }
    for (const std::string& symbol : symbols) {
        const auto found = ids_.find(symbol);
        if (found != ids_.end()) ids->push_back(found->second);
    }
}

std::vector<std::int32_t> ClipTokenizer::encode(const std::string& raw) const {
    std::string text;
    for (unsigned char c : raw) text.push_back(static_cast<char>(c < 128 ? std::tolower(c) : ' '));

    std::vector<std::int32_t> ids = {kStartOfText};
    // Words: a contraction, a run of letters, one digit, or a run of other symbols.
    for (size_t i = 0; i < text.size();) {
        size_t length = contraction_length(text, i);
        if (length == 0) {
            if (is_letter(text[i])) {
                while (i + length < text.size() && is_letter(text[i + length])) ++length;
            } else if (is_digit(text[i])) {
                length = 1;
            } else if (is_symbol(text[i])) {
                while (i + length < text.size() && is_symbol(text[i + length])) ++length;
            } else {  // white space and control characters separate words
                ++i;
                continue;
            }
        }
        append_word(text.substr(i, length), &ids);
        i += length;
    }
    ids.push_back(kEndOfText);

    if (ids.size() > kContextLength) {  // truncate, keeping the end token
        ids.resize(kContextLength);
        ids.back() = kEndOfText;
    }
    ids.resize(kContextLength, 0);
    return ids;
}

} // namespace yoloe
