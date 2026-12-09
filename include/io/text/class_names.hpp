#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace yoloe {

// The text prompt as typed: the names of the classes to detect.
struct ClassNames {
    std::uint64_t sequence = 0;       // +1 every time a new list is applied
    std::vector<std::string> names;   // 1..max_classes, no duplicates
};

// Splits "person, cup, cell phone" at the commas and trims the names.
// Empty names and repeated names are dropped. Returns false and sets `error`
// if nothing is left or there are more than `max_classes` names.
bool parse_class_names(const std::string& text, int max_classes,
                       std::vector<std::string>* names, std::string* error);

} // namespace yoloe
