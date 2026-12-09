#include "postprocess/text_prompt.hpp"

#include <fstream>
#include <iostream>

namespace yoloe {

bool load_head_constants(const std::string& path, HeadConstants* out) {
    std::ifstream file(path);
    for (int level = 0; level < kNumLevels; ++level) {
        int stride = 0;
        if (!(file >> stride >> out->scale[level] >> out->bias[level]) || stride != kStrides[level]) {
            std::cerr << "[TextPrompt] cannot read head constants from " << path
                      << " (expected 3 lines: `stride scale bias` for stride 8, 16, 32)\n";
            return false;
        }
    }
    return true;
}

bool load_text_prompt(const std::string& classes_path, const std::string& cls_pe_path, TextPrompt* out) {
    out->sequence = 0;
    out->names.clear();
    std::ifstream classes(classes_path);
    for (std::string line; std::getline(classes, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) out->names.push_back(line);
    }
    if (out->names.empty()) {
        std::cerr << "[TextPrompt] no class names in " << classes_path << "\n";
        return false;
    }

    std::ifstream file(cls_pe_path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file ? static_cast<std::streamoff>(file.tellg()) : -1;
    const size_t count = out->names.size() * kEmbedChannels;
    if (bytes != static_cast<std::streamoff>(count * sizeof(float))) {
        std::cerr << "[TextPrompt] " << cls_pe_path << " has " << bytes << " bytes, expected "
                  << count * sizeof(float) << " (" << out->names.size() << " classes x "
                  << kEmbedChannels << " float32)\n";
        return false;
    }
    out->cls_pe.resize(count);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out->cls_pe.data()), bytes);
    return static_cast<bool>(file);
}

} // namespace yoloe
