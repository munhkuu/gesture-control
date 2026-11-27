#include "engine.h"

#include <algorithm>
#include <cstdio>

namespace gc {

std::vector<double> OneEuro::operator()(const std::vector<double>& x, double t) {
    if (!has_) {
        x_ = x;
        dx_.assign(x.size(), 0.0);
        t_ = t;
        has_ = true;
        return x;
    }
    double dt = std::max(t - t_, 1e-4);
    double a_d = alpha(d_cutoff_, dt);
    double n2 = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double dx = (x[i] - x_[i]) / dt;
        dx_[i] = a_d * dx + (1 - a_d) * dx_[i];
        n2 += dx_[i] * dx_[i];
    }
    double cutoff = min_cutoff_ + beta_ * std::sqrt(n2);
    double a = alpha(cutoff, dt);
    for (size_t i = 0; i < x.size(); ++i) x_[i] = a * x[i] + (1 - a) * x_[i];
    t_ = t;
    return x_;
}

Engine::Engine(Settings s) : s_(s) { reset_gesture_state(); }

void Engine::reset_gesture_state() {
    pinch_active_ = pinch_moved_ = false;
    pinch_max_move_ = 0;
    scroll_has_last_ = false;
    scroll_acc_ = 0;
    palm_active_ = palm_fired_ = false;
    fist_fired_ = false;
    cursor_.reset();
    scroll_f_.reset();
}

std::vector<Event> Engine::tap(double t, const Pts& p) {
    // click = thumb and index close then open again quickly, palm still; raw geometry every frame
    double d = pinch_distance(p);
    V2 palm = pinch_point(p);
    if (!tap_active_) {
        if (d > s_.tap_open) {
            tap_last_open_ = t;
            return {};
        }
        auto e = rules::extended(p);
        bool ok_sign = rules::index_open(p) && (e.middle + e.ring + e.pinky) >= 2;
        bool fresh = t - tap_last_open_ <= s_.tap_open_before_s;   // came from a clearly open hand
        if (d < s_.tap_close && ok_sign && fresh) {
            tap_active_ = true;
            tap_t0_ = t;
            tap_origin_ = palm;
            tap_frames_ = 1;
            tap_move_ = 0;
        }
        return {};
    }
    tap_move_ = std::max(tap_move_, norm(palm - tap_origin_));
    if (d <= s_.tap_open) {
        ++tap_frames_;
        return {};
    }
    double held = t - tap_t0_;
    std::string why;
    char buf[96];
    if (tap_frames_ < s_.tap_min_frames) {
        std::snprintf(buf, sizeof buf, "no click: only %d frame closed (a flicker)", tap_frames_);
        why = buf;
    } else if (tap_move_ > s_.move_start) {
        why = "no click: hand moved (that was a cursor move)";
    } else if (held > s_.tap_max_s) {
        std::snprintf(buf, sizeof buf, "no click: held %.2fs, max %.2fs", held, s_.tap_max_s);
        why = buf;
    } else {
        why = "CLICK";
    }
    std::snprintf(buf, sizeof buf, "last pinch %.2fs, moved %.3f -> ", held, tap_move_);
    last_pinch = buf + why;
    tap_active_ = false;
    if (why == "CLICK") return {Event{"click", 0, 0, 0, true, t}};
    return {};
}

std::vector<Event> Engine::update(double t, const std::optional<std::string>& label, const Pts* pts) {
    if (!label) {
        if (stable) reset_gesture_state();
        if (tap_active_) last_pinch = "no click: hand left the camera";
        tap_active_ = false;
        stable.reset();
        run_ = Run{};
        wrist_hist_.clear();
        return {};
    }
    const Pts& p = *pts;
    const std::string& lab = *label;

    if (run_.label && *run_.label == lab) {
        ++run_.n;
        run_.last = t;
    } else {
        run_ = Run{lab, t, t, 1};
    }

    std::vector<Event> events;
    if (run_.n >= s_.hold_frames && stable != label) {
        reset_gesture_state();
        stable = lab;
        stable_since_ = run_.start;
    }

    // the on/off switch works even when off
    if (stable == "fist" && lab == "fist") {
        if (!fist_fired_ && t - stable_since_ >= s_.fist_hold_s) {
            enabled = !enabled;
            fist_fired_ = true;
            events.push_back(Event{"toggle", 0, 0, 0, enabled, t});
        }
    }
    if (!enabled) {
        tap_active_ = false;
        return events;   // only toggles get here
    }

    for (auto& e : tap(t, p)) events.push_back(e);
    if (stable == label) {
        std::vector<Event> g;
        if (lab == "pinch") g = pinch(t, p);
        else if (lab == "two_finger") g = scroll(t, p);
        else if (lab == "open_palm") g = hold(t, p, "open_palm", s_.palm_hold_s);
        else if (!is_builtin(lab)) g = hold(t, p, lab, s_.custom_hold_s);   // custom gesture
        for (auto& e : g) events.push_back(e);
    }

    bool stable_ok = !stable || *stable == "open_palm" || *stable == "none";
    if (stable_ok && (lab == "open_palm" || lab == "none")) {
        for (auto& e : swipe(t, p)) events.push_back(e);
    } else {
        wrist_hist_.clear();
    }
    return events;
}

std::vector<Event> Engine::pinch(double t, const Pts& pts) {
    V2 pp = pinch_point(pts);
    auto f = cursor_({pp.x, pp.y}, t);
    V2 p{f[0], f[1]};
    if (!pinch_active_) {
        pinch_active_ = true;
        pinch_origin_ = p;
        pinch_last_ = p;
        return {};
    }
    pinch_max_move_ = std::max(pinch_max_move_, norm(p - pinch_origin_));
    if (!pinch_moved_ && pinch_max_move_ > s_.move_start) pinch_moved_ = true;
    V2 d = p - pinch_last_;
    pinch_last_ = p;
    if (!pinch_moved_) return {};
    double speed = norm(d);
    double gain = s_.cursor_gain * (1 + s_.cursor_accel * std::min(speed * 30, 1.0));
    return {Event{"move", d.x * gain, d.y * gain, 0, true, t}};
}

std::vector<Event> Engine::scroll(double t, const Pts& p) {
    double y = scroll_f_({p[INDEX[3]][1]}, t)[0];
    if (!scroll_has_last_) {
        scroll_has_last_ = true;
        scroll_last_ = y;
        return {};
    }
    double dy = scroll_last_ - y;   // hand up = positive
    scroll_last_ = y;
    if (s_.scroll_invert) dy = -dy;
    scroll_acc_ += dy * s_.scroll_gain;
    int ticks = static_cast<int>(scroll_acc_);   // truncates toward zero, like Python int()
    if (ticks == 0) return {};
    scroll_acc_ -= ticks;
    return {Event{"scroll", 0, 0, ticks, true, t}};
}

std::vector<Event> Engine::hold(double t, const Pts& p, const std::string& kind, double hold_s) {
    V2 w = xy(p, WRIST);
    if (!palm_active_ || norm(w - palm_origin_) > s_.palm_still) {
        palm_active_ = true;   // moving hand: restart the hold
        palm_t0_ = t;
        palm_origin_ = w;
        return {};
    }
    if (!palm_fired_ && t - palm_t0_ >= hold_s) {
        palm_fired_ = true;
        return {Event{kind, 0, 0, 0, true, t}};
    }
    return {};
}

std::vector<Event> Engine::swipe(double t, const Pts& p) {
    double x = p[WRIST][0], y = p[WRIST][1];
    auto& h = wrist_hist_;
    h.push_back({t, x, y});
    while (!h.empty() && t - h.front().t > s_.swipe_window_s) h.pop_front();
    if (t - last_swipe_ < s_.swipe_cooldown_s || h.size() < 3) return {};
    double dx = x - h.front().x, dy = y - h.front().y;
    if (std::fabs(dx) >= s_.swipe_dist && std::fabs(dy) < 0.6 * std::fabs(dx)) {
        last_swipe_ = t;
        h.clear();
        palm_active_ = false;   // a swipe must not also pause the video
        palm_fired_ = true;
        return {Event{dx > 0 ? "swipe_right" : "swipe_left", 0, 0, 0, true, t}};
    }
    return {};
}

}  // namespace gc
