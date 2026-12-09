#pragma once

#include <yaml-cpp/yaml.h>

#include <string>
#include <type_traits>

namespace yoloe {

// config.yaml, loaded once at startup.
class Config {
public:
    static Config& instance() {
        static Config inst;
        return inst;
    }

    void load(const std::string& path) { root_ = YAML::LoadFile(path); }

    const YAML::Node& root() const { return root_; }

private:
    Config() = default;
    YAML::Node root_;
};

// Every key is optional: `dst` keeps its default when the key is missing.
template <typename T>
void read_key(const YAML::Node& section, const char* key, T& dst) {
    if (section && section[key]) dst = section[key].as<std::decay_t<T>>();
}

} // namespace yoloe
