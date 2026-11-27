// A small TOML reader: enough for config.toml ([settings], [profiles.NAME], key = number|bool|"string",
// # comments). Anything it doesn't understand is an error, never silently ignored.
#include "settings.h"

#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace gc {

namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::string strip_comment(const std::string& s) {
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"') in_str = !in_str;
        if (s[i] == '#' && !in_str) return s.substr(0, i);
    }
    return s;
}

struct Value {
    enum { NUM, BOOL, STR } type;
    double num = 0;
    bool b = false;
    std::string str;
};

Value parse_value(const std::string& v, int line) {
    Value out{Value::NUM, 0, false, {}};
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
        out.type = Value::STR;
        out.str = v.substr(1, v.size() - 2);
        if (out.str.find('\\') != std::string::npos)
            throw std::runtime_error("config.toml line " + std::to_string(line) + ": backslashes aren't supported");
        return out;
    }
    if (v == "true" || v == "false") {
        out.type = Value::BOOL;
        out.b = v == "true";
        return out;
    }
    try {
        size_t used = 0;
        out.num = std::stod(v, &used);
        if (used != v.size()) throw std::invalid_argument("trailing");
    } catch (const std::exception&) {
        throw std::runtime_error("config.toml line " + std::to_string(line) + ": can't read value '" + v + "'");
    }
    return out;
}

using Setter = std::function<void(Settings&, const Value&)>;

template <class T>
Setter setter(T Settings::*field) {
    return [field](Settings& s, const Value& v) {
        if constexpr (std::is_same_v<T, bool>) {
            if (v.type != Value::BOOL) throw std::runtime_error("expected true or false");
            s.*field = v.b;
        } else {
            if (v.type == Value::STR) throw std::runtime_error("expected a number");
            s.*field = static_cast<T>(v.type == Value::BOOL ? v.b : v.num);   // int(...) truncates, like Python
        }
    };
}

const std::map<std::string, Setter>& setters() {
    static const std::map<std::string, Setter> m = {
        {"hold_frames", setter(&Settings::hold_frames)},
        {"tap_max_s", setter(&Settings::tap_max_s)},
        {"tap_close", setter(&Settings::tap_close)},
        {"tap_open", setter(&Settings::tap_open)},
        {"tap_min_frames", setter(&Settings::tap_min_frames)},
        {"tap_open_before_s", setter(&Settings::tap_open_before_s)},
        {"move_start", setter(&Settings::move_start)},
        {"cursor_gain", setter(&Settings::cursor_gain)},
        {"cursor_accel", setter(&Settings::cursor_accel)},
        {"scroll_gain", setter(&Settings::scroll_gain)},
        {"scroll_invert", setter(&Settings::scroll_invert)},
        {"palm_hold_s", setter(&Settings::palm_hold_s)},
        {"palm_still", setter(&Settings::palm_still)},
        {"custom_hold_s", setter(&Settings::custom_hold_s)},
        {"idle_after_s", setter(&Settings::idle_after_s)},
        {"idle_every", setter(&Settings::idle_every)},
        {"notify", setter(&Settings::notify)},
        {"fist_hold_s", setter(&Settings::fist_hold_s)},
        {"swipe_dist", setter(&Settings::swipe_dist)},
        {"swipe_window_s", setter(&Settings::swipe_window_s)},
        {"swipe_cooldown_s", setter(&Settings::swipe_cooldown_s)},
        {"min_confidence", setter(&Settings::min_confidence)},
        {"require_rules_agree", setter(&Settings::require_rules_agree)},
    };
    return m;
}

}  // namespace

Config parse_config(const std::string& text, const std::string& profile) {
    Config cfg;
    cfg.profile = profile;
    std::map<std::string, std::map<std::string, std::string>> profiles;
    std::string section;
    std::istringstream in(text);
    std::string raw;
    int line = 0;
    while (std::getline(in, raw)) {
        ++line;
        std::string s = trim(strip_comment(raw));
        if (s.empty()) continue;
        if (s.front() == '[') {
            if (s.back() != ']') throw std::runtime_error("config.toml line " + std::to_string(line) + ": bad section");
            section = trim(s.substr(1, s.size() - 2));
            if (section != "settings" && section.rfind("profiles.", 0) != 0)
                throw std::runtime_error("config.toml: unknown section [" + section + "]");
            if (section.rfind("profiles.", 0) == 0) profiles[section.substr(9)];
            continue;
        }
        size_t eq = s.find('=');
        if (eq == std::string::npos) throw std::runtime_error("config.toml line " + std::to_string(line) + ": expected key = value");
        std::string key = trim(s.substr(0, eq));
        Value v = parse_value(trim(s.substr(eq + 1)), line);
        if (section == "settings") {
            auto it = setters().find(key);
            if (it == setters().end()) throw std::runtime_error("unknown setting in config.toml: " + key);
            try {
                it->second(cfg.settings, v);
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("config.toml line " + std::to_string(line) + " (" + key + "): " + e.what());
            }
        } else if (section.rfind("profiles.", 0) == 0) {
            if (v.type != Value::STR)
                throw std::runtime_error("config.toml line " + std::to_string(line) + ": actions must be \"quoted\"");
            profiles[section.substr(9)][key] = v.str;
        } else {
            throw std::runtime_error("config.toml line " + std::to_string(line) + ": key outside a section");
        }
    }
    if (profile != "default" && !profiles.count(profile)) {
        std::string have;
        for (auto& [k, _] : profiles) have += (have.empty() ? "" : ", ") + k;
        throw std::runtime_error("profile '" + profile + "' not in config.toml; have " + have);
    }
    for (auto& [k, v] : profiles["default"]) cfg.actions[k] = v;
    if (profile != "default")
        for (auto& [k, v] : profiles[profile]) cfg.actions[k] = v;
    return cfg;
}

Config load_config(const std::string& path, const std::string& profile) {
    std::ifstream f(path);
    if (!f) {
        Config cfg;
        cfg.profile = profile;
        return cfg;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_config(ss.str(), profile);
}

}  // namespace gc
