// Settings and action profiles from config.toml (the same file the Python version reads).
#pragma once

#include <map>
#include <string>

namespace gc {

struct Settings {
    int hold_frames = 4;
    double tap_max_s = 0.5, tap_close = 0.30, tap_open = 0.50;
    int tap_min_frames = 2;
    double tap_open_before_s = 0.6, move_start = 0.015;
    double cursor_gain = 2200.0, cursor_accel = 1.5;
    double scroll_gain = 60.0;
    bool scroll_invert = false;
    double palm_hold_s = 0.5, palm_still = 0.03;
    double custom_hold_s = 0.6;
    double idle_after_s = 8.0;
    int idle_every = 6;
    bool notify = true;
    double fist_hold_s = 1.0;
    double swipe_dist = 0.18, swipe_window_s = 0.35, swipe_cooldown_s = 0.6;
    double min_confidence = 1.0;
    bool require_rules_agree = true;
};

struct Config {
    Settings settings;
    std::map<std::string, std::string> actions{
        {"swipe_right", "alt+tab"}, {"swipe_left", "alt+shift+tab"}, {"open_palm", "playpause"}};
    std::string profile = "default";
};

// Throws std::runtime_error on unknown settings, bad values or a missing profile.
Config load_config(const std::string& path, const std::string& profile = "default");
Config parse_config(const std::string& text, const std::string& profile = "default");

}  // namespace gc
